"""Router HTTP & SSE percakapan chatbot (kontrak-chatbot.md 5.1-5.2, 5.7)."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import suppress
from functools import partial

import anyio
from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError

from app.chatbot.agent import TurnMetrics, run_turn
from app.chatbot.auth import ChatAuthError, ChatClaims, verify_chat_token
from app.chatbot.cart import MAX_LINES, CartLine
from app.chatbot.catalog import Catalog
from app.chatbot.config import Settings
from app.chatbot.metrics import MetricsRequest, collect_metrics
from app.chatbot.nest_client import UpstreamError
from app.chatbot.runtime import ChatbotRuntime
from app.chatbot.store import IntentReview, SessionStore, StoreError, TurnRecord
from app.core.artifacts import ArtifactError
from app.core.logging import configure_json_logger
from app.core.security import safe_token_equal

HEARTBEAT_SECONDS = 15.0
logger = configure_json_logger('chatbot')


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    cart: list[CartLine] = Field(default_factory=list, max_length=MAX_LINES)
    # Hanya untuk metrik pemakaian tombol; model membaca labelnya dari `message`.
    quickReplyId: str | None = Field(default=None, max_length=20)
    clientMessageId: uuid.UUID


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def register_chatbot_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def api_error(_: Request, error: ApiError) -> JSONResponse:
        return JSONResponse({'kode': error.code, 'pesan': error.message}, status_code=error.status)

    @app.exception_handler(StoreError)
    async def store_error(_: Request, error: StoreError) -> JSONResponse:
        logger.error(json.dumps({'msg': 'store_error', 'error': str(error)}))
        return JSONResponse(
            {'kode': 'UPSTREAM_UNAVAILABLE', 'pesan': 'Asisten sedang tidak tersedia.'},
            status_code=503,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, __: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            {'kode': 'INVALID_REQUEST', 'pesan': 'Permintaan tidak valid.'}, status_code=422
        )


def create_chatbot_router(runtime: ChatbotRuntime, settings: Settings) -> APIRouter:
    router = APIRouter(tags=['chatbot'])

    def auth_error(error: ChatAuthError) -> ApiError:
        status = 403 if error.code == 'CHATBOT_DISABLED' else 401
        return ApiError(status, error.code, error.message)

    def authenticate(request: Request) -> ChatClaims:
        if not settings.chatbot_enabled:
            raise ApiError(403, 'CHATBOT_DISABLED', 'Chatbot sedang dinonaktifkan.')
        header = request.headers.get('authorization', '')
        token = header[7:].strip() if header.lower().startswith('bearer ') else ''
        try:
            return verify_chat_token(token, settings.chat_session_public_key)
        except ChatAuthError as error:
            raise auth_error(error) from error

    @router.get('/v1/chat/history')
    async def history(request: Request) -> dict:
        assert runtime.store is not None
        entries = await runtime.store.history(authenticate(request))
        return {
            'pesan': [
                {
                    'peran': 'pengguna' if entry['role'] == 'user' else 'asisten',
                    'teks': entry['content'],
                    'kartu': entry['cards'],
                }
                for entry in entries
            ]
        }

    def require_service_token(request: Request) -> None:
        expected = settings.chatbot_service_token
        given = request.headers.get('x-service-token', '')
        if not expected or not given or not safe_token_equal(given, expected):
            raise ApiError(401, 'SERVICE_TOKEN_INVALID', 'Token layanan tidak valid.')

    @router.post('/v1/internal/metrics')
    async def metrics(request: Request, body: MetricsRequest) -> dict:
        # Hanya Nest yang memanggil ini (kontrak-chatbot.md 5.7); isinya angka, tanpa teks.
        require_service_token(request)
        engine = getattr(runtime.store, 'engine', None)
        if engine is None:
            raise ApiError(503, 'METRICS_UNAVAILABLE', 'Metrik membutuhkan DATABASE_URL.')
        try:
            result = await collect_metrics(engine, body)
        except SQLAlchemyError as error:
            raise StoreError(error.__class__.__name__) from error
        # Tanda beta dilepas lewat konfigurasi setelah validasi Fase V terpenuhi.
        for aggregate in [*result['tenants'], result['combined']]:
            if aggregate is not None:
                aggregate['intents']['beta'] = settings.intent_beta
        return result

    @router.post('/v1/internal/intent/reload')
    async def reload_intent(request: Request) -> dict:
        # Rollback model: ganti pointer S3 (atau INTENT_MODEL_PATH), lalu panggil ini.
        require_service_token(request)
        if runtime.intent is None or not settings.intent_enabled:
            raise ApiError(503, 'INTENT_DISABLED', 'Pelabelan intent dinonaktifkan.')
        try:
            loaded = await runtime.intent.reload()
        except ArtifactError as error:
            logger.error(json.dumps({'msg': 'intent_reload_failed', 'error': str(error)}))
            raise ApiError(503, 'MODEL_UNAVAILABLE', 'Model intent gagal dimuat.') from error
        return {
            'status': 'reloaded',
            'modelVersion': loaded.manifest.model_version,
            'source': loaded.source,
        }

    @router.post('/v1/chat/messages')
    async def chat(request: Request, body: ChatRequest) -> StreamingResponse:
        claims = authenticate(request)
        message = body.message.strip()
        if not message or len(message) > settings.max_message_length:
            raise ApiError(
                422,
                'MESSAGE_TOO_LONG',
                f'Pesan maksimal {settings.max_message_length} karakter.',
            )
        assert runtime.store is not None
        assert runtime.context is not None
        assert runtime.llm is not None
        store: SessionStore = runtime.store
        client_message_id = str(body.clientMessageId)
        replay = await store.replay(claims, client_message_id)
        if replay is not None:
            # Retry pesan yang sama: kirim ulang hasil tersimpan tanpa memanggil LLM.
            return _stream(_replay(replay))
        try:
            session = await store.load(claims, settings.history_turns)
        except ChatAuthError as error:
            raise auth_error(error) from error
        # Batas per IP ada di proxy Nest: di sini semua permintaan datang dari IP Nest.
        if session.message_count >= settings.max_messages_per_session:
            raise ApiError(429, 'RATE_LIMITED', 'Terlalu banyak pesan. Coba lagi sebentar lagi.')
        try:
            context = await runtime.context.get_context(claims)
        except ChatAuthError as error:
            raise auth_error(error) from error
        except UpstreamError as error:
            raise ApiError(
                503, 'UPSTREAM_UNAVAILABLE', 'Asisten sedang tidak tersedia. Pesan lewat menu, ya.'
            ) from error
        # Atomik di penyimpanan: satu giliran berjalan per sesi, juga lintas container.
        if not await store.begin_turn(
            claims, client_message_id, message, quick_reply=body.quickReplyId is not None
        ):
            raise ApiError(409, 'TURN_IN_PROGRESS', 'Tunggu balasan sebelumnya selesai.')

        catalog = Catalog(context)
        menu_names = tuple(item.name for item in catalog.ordered())
        # Diambil sebelum giliran berjalan: agen menambah riwayat sesi selama giliran.
        previous_reply = next(
            (
                entry['content']
                for entry in reversed(session.history)
                if entry['role'] == 'assistant'
            ),
            '',
        )
        route_decision = None
        if settings.intent_enabled and runtime.intent is not None:
            try:
                route_decision = await runtime.intent.route_message(
                    previous_reply, message, menu_names
                )
            except Exception as error:
                logger.warning(
                    json.dumps({'msg': 'intent_router_failed', 'error': error.__class__.__name__})
                )
        turn_metrics = TurnMetrics()
        source = run_turn(
            runtime.llm,
            catalog,
            session,
            body.cart,
            message,
            max_steps=settings.max_tool_steps,
            max_output_tokens=settings.max_output_tokens,
            history_turns=settings.history_turns,
            metrics=turn_metrics,
            complaints=settings.complaints_enabled and runtime.complaints is not None,
            recommender=(
                partial(runtime.recommender.fetch, claims) if runtime.recommender else None
            ),
            route_decision=route_decision,
            provider_name=settings.llm_provider,
        )

        async def events() -> AsyncIterator[dict]:
            recorded: list[dict] = []
            try:
                async for item in source:
                    recorded.append(item)
                    yield item
            finally:
                last = recorded[-1]['event'] if recorded else ''
                status = {'selesai': 'completed', 'galat': 'failed'}.get(last, 'aborted')
                cost = (
                    turn_metrics.input_tokens * settings.llm_price_input_per_mtok
                    + turn_metrics.output_tokens * settings.llm_price_output_per_mtok
                ) / 1_000_000
                record = TurnRecord(
                    client_message_id,
                    status,
                    recorded,
                    session,
                    tools=turn_metrics.tools,
                    input_tokens=turn_metrics.input_tokens,
                    output_tokens=turn_metrics.output_tokens,
                    cost_estimate=cost,
                    latency_ms=round(turn_metrics.total_ms),
                    first_text_ms=(
                        round(turn_metrics.first_text_ms)
                        if turn_metrics.first_text_ms is not None
                        else None
                    ),
                )
                # Klien yang memutus koneksi membatalkan task; status tetap harus tersimpan.
                with anyio.CancelScope(shield=True):
                    try:
                        await store.finish_turn(claims, record)
                    except StoreError as error:
                        logger.error(json.dumps({'msg': 'store_error', 'error': str(error)}))
                _log_turn(
                    claims, turn_metrics, status, cost, quick_reply=body.quickReplyId is not None
                )
                if turn_metrics.complaints and runtime.complaints is not None:
                    runtime.run_in_background(
                        _send_complaints(
                            runtime, claims, client_message_id, list(turn_metrics.complaints)
                        )
                    )
                if settings.intent_enabled and runtime.intent is not None:
                    runtime.run_in_background(
                        _label_intent(
                            runtime,
                            claims,
                            client_message_id,
                            list(turn_metrics.tools),
                            previous_reply,
                            message,
                            tuple(item.name for item in catalog.ordered()),
                            ''.join(
                                item['data']['delta']
                                for item in recorded
                                if item['event'] == 'teks'
                            ),
                        )
                    )

        return _stream(events())

    return router


async def _send_complaints(
    runtime: ChatbotRuntime, claims: ChatClaims, client_message_id: str, complaints: list[dict]
) -> None:
    """Kirim keluhan setelah giliran; kegagalan hanya dicatat, balasan tidak berubah."""
    assert runtime.complaints is not None
    fields = {
        'tenant_id': claims.tenant_id,
        'session_id': claims.session_id,
        # Tanpa ringkasan: isi keluhan hanya disimpan di Nest.
        'categories': [complaint['category'] for complaint in complaints],
    }
    try:
        with anyio.fail_after(runtime.settings.nest_timeout_seconds * 3):
            await runtime.complaints.send(claims, client_message_id, complaints)
    except Exception as error:  # tugas latar tidak boleh menjatuhkan apa pun
        logger.error(
            json.dumps({'msg': 'complaint_send_failed', **fields, 'error': str(error)[:200]})
        )
        return
    logger.info(json.dumps({'msg': 'complaint_sent', **fields}))


async def _label_intent(
    runtime: ChatbotRuntime,
    claims: ChatClaims,
    client_message_id: str,
    tools: list[str],
    previous: str,
    message: str,
    menu_names: tuple[str, ...],
    reply: str,
) -> None:
    """Label intent setelah giliran; galat apa pun hanya dicatat, tidak memengaruhi chat."""
    assert runtime.intent is not None and runtime.store is not None
    settings = runtime.settings
    try:
        with anyio.fail_after(settings.intent_timeout_seconds):
            result = await runtime.intent.label(tools, previous, message, menu_names, reply)
            if result is None:
                logger.info(json.dumps({'msg': 'chat_intent', 'intent': None}))
                return
            review = (
                IntentReview(
                    previous, message, result.review_reason, settings.intent_review_daily_limit
                )
                if result.review_reason
                else None
            )
            await runtime.store.set_intent(claims, client_message_id, result, review)
    except Exception as error:  # tugas latar tidak boleh menjatuhkan apa pun
        logger.error(
            json.dumps(
                {
                    'msg': 'chat_intent_failed',
                    'tenant_id': claims.tenant_id,
                    'session_id': claims.session_id,
                    'error': error.__class__.__name__,
                }
            )
        )
        return
    # Tanpa isi pesan, sama seperti chat_turn.
    logger.info(
        json.dumps(
            {
                'msg': 'chat_intent',
                'tenant_id': claims.tenant_id,
                'session_id': claims.session_id,
                'intent': result.intent,
                'intent_source': result.source,
                'confidence': result.confidence,
                'model_version': result.model_version,
                'tokens_in': result.tokens_in,
                'tokens_out': result.tokens_out,
                'review': result.review_reason,
                'secondary': list(result.secondary),
                'topic': result.topic,
                'unanswered': result.unanswered,
            }
        )
    )


def _stream(source: AsyncIterator[dict]) -> StreamingResponse:
    return StreamingResponse(
        _with_heartbeat(source),
        media_type='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
    )


async def _replay(events: list[dict]) -> AsyncIterator[dict]:
    for item in events:
        yield item


async def _with_heartbeat(source: AsyncIterator[dict]) -> AsyncIterator[str]:
    iterator = aiter(source)
    pending = asyncio.ensure_future(anext(iterator))
    try:
        while True:
            done, _ = await asyncio.wait({pending}, timeout=HEARTBEAT_SECONDS)
            if not done:
                yield ': ping\n\n'
                continue
            try:
                item = pending.result()
            except StopAsyncIteration:
                return
            data = json.dumps(item['data'], ensure_ascii=False)
            yield f'event: {item["event"]}\ndata: {data}\n\n'
            pending = asyncio.ensure_future(anext(iterator))
    finally:
        # Klien memutus koneksi: batalkan panggilan LLM yang sedang berjalan, lalu tutup
        # sumber event (yang menyimpan status giliran) tanpa ikut dibatalkan.
        pending.cancel()
        with anyio.CancelScope(shield=True):
            with suppress(asyncio.CancelledError, StopAsyncIteration):
                await pending
            if hasattr(iterator, 'aclose'):
                await iterator.aclose()


def _log_turn(
    claims: ChatClaims, metrics: TurnMetrics, status: str, cost: float, *, quick_reply: bool
) -> None:
    # Tanpa isi pesan: hanya angka untuk pemantauan biaya, latensi, dan galat (PRD bagian 9).
    logger.info(
        json.dumps(
            {
                'msg': 'chat_turn',
                'status': status,
                'tenant_id': claims.tenant_id,
                'session_id': claims.session_id,
                'quick_reply': quick_reply,
                'llm_calls': metrics.llm_calls,
                'input_tokens': metrics.input_tokens,
                'output_tokens': metrics.output_tokens,
                'cost_usd': round(cost, 6),
                'tools': metrics.tools,
                'first_text_ms': round(metrics.first_text_ms or 0),
                'total_ms': round(metrics.total_ms),
                'leaked_tool_text': metrics.leaked_tool_text,
                'error': metrics.error,
            }
        )
    )
