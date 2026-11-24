"""Endpoint percakapan (kontrak-chatbot.md 5.1-5.2)."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

import anyio
import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError

from app.agent import TurnMetrics, run_turn
from app.auth import ChatAuthError, ChatClaims, verify_chat_token
from app.cart import MAX_LINES, CartLine
from app.catalog import Catalog
from app.config import Settings, get_settings
from app.llm.base import LLM
from app.llm.factory import create_llm
from app.metrics import MetricsRequest, collect_metrics
from app.nest_client import ContextProvider, NestContextProvider, UpstreamError
from app.sentiment import (
    SentimentRuntime,
    SentimentSettings,
    create_sentiment_router,
    get_sentiment_settings,
)
from app.store import InMemorySessionStore, SessionStore, StoreError, TurnRecord

HEARTBEAT_SECONDS = 15.0
logger = logging.getLogger('chatbot')


def _configure_logging() -> None:
    # Uvicorn hanya mengatur loggernya sendiri; tanpa ini log INFO giliran chat hilang.
    if logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    cart: list[CartLine] = Field(default_factory=list, max_length=MAX_LINES)
    # Hanya untuk metrik pemakaian tombol; model membaca labelnya dari `message`.
    quickReplyId: str | None = Field(default=None, max_length=20)
    clientMessageId: uuid.UUID


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def create_app(
    settings: Settings | None = None,
    llm: LLM | None = None,
    context_provider: ContextProvider | None = None,
    store: SessionStore | None = None,
    sentiment_settings: SentimentSettings | None = None,
    sentiment_runtime: SentimentRuntime | None = None,
) -> FastAPI:
    explicit_settings = settings is not None
    settings = settings or get_settings()
    if sentiment_settings is None:
        sentiment_settings = (
            SentimentSettings(_env_file=None, chatbot_service_token=settings.chatbot_service_token)
            if explicit_settings
            else get_sentiment_settings()
        )
    sentiment = sentiment_runtime or SentimentRuntime(sentiment_settings)
    _configure_logging()
    resources: dict = {'llm': llm, 'context': context_provider, 'store': store}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = engine = None
        if resources['context'] is None:
            client = httpx.AsyncClient(
                base_url=settings.nest_url, timeout=settings.nest_timeout_seconds
            )
            resources['context'] = NestContextProvider(client, settings.chatbot_service_token)
        if resources['llm'] is None:
            resources['llm'] = create_llm(settings)
        if resources['store'] is None:
            if settings.database_url:
                from app.db import PostgresSessionStore, create_engine

                engine = create_engine(settings.database_url)
                resources['store'] = PostgresSessionStore(engine)
            else:
                logger.warning('DATABASE_URL kosong: riwayat chat disimpan di memori proses.')
                resources['store'] = InMemorySessionStore()
        app.state.store = resources['store']
        app.state.sentiment_runtime = sentiment
        await sentiment.startup()
        purge = asyncio.create_task(_purge_forever(resources['store'], settings))
        yield
        purge.cancel()
        with suppress(asyncio.CancelledError):
            await purge
        if client:
            await client.aclose()
        if engine:
            await engine.dispose()

    app = FastAPI(title='Tumbass AI', version='0.1.0', lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_origin_regex=settings.cors_origin_regex or None,
        allow_credentials=False,
        allow_methods=['GET', 'POST'],
        allow_headers=['Authorization', 'Content-Type'],
    )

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

    @app.get('/health')
    async def health() -> dict:
        sentiment_status = sentiment.health()
        return {
            'status': 'ok',
            'version': app.version,
            'sentiment_ready': sentiment_status.ready,
            'sentiment_model_version': sentiment_status.modelVersion,
        }

    app.include_router(create_sentiment_router(sentiment, sentiment_settings))

    @app.get('/v1/chat/history')
    async def history(request: Request) -> dict:
        entries = await resources['store'].history(authenticate(request))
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

    @app.post('/v1/internal/metrics')
    async def metrics(request: Request, body: MetricsRequest) -> dict:
        # Hanya Nest yang memanggil ini (kontrak-chatbot.md 5.7); isinya angka, tanpa teks.
        expected = settings.chatbot_service_token
        given = request.headers.get('x-service-token', '')
        if not expected or not hmac.compare_digest(given.encode(), expected.encode()):
            raise ApiError(401, 'SERVICE_TOKEN_INVALID', 'Token layanan tidak valid.')
        engine = getattr(resources['store'], 'engine', None)
        if engine is None:
            raise ApiError(503, 'METRICS_UNAVAILABLE', 'Metrik membutuhkan DATABASE_URL.')
        try:
            return await collect_metrics(engine, body)
        except SQLAlchemyError as error:
            raise StoreError(error.__class__.__name__) from error

    @app.post('/v1/chat/messages')
    async def chat(request: Request, body: ChatRequest) -> StreamingResponse:
        claims = authenticate(request)
        message = body.message.strip()
        if not message or len(message) > settings.max_message_length:
            raise ApiError(
                422,
                'MESSAGE_TOO_LONG',
                f'Pesan maksimal {settings.max_message_length} karakter.',
            )
        store: SessionStore = resources['store']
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
            context = await resources['context'].get_context(claims)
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

        metrics = TurnMetrics()
        source = run_turn(
            resources['llm'],
            Catalog(context),
            session,
            body.cart,
            message,
            max_steps=settings.max_tool_steps,
            max_output_tokens=settings.max_output_tokens,
            history_turns=settings.history_turns,
            metrics=metrics,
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
                    metrics.input_tokens * settings.llm_price_input_per_mtok
                    + metrics.output_tokens * settings.llm_price_output_per_mtok
                ) / 1_000_000
                record = TurnRecord(
                    client_message_id,
                    status,
                    recorded,
                    session,
                    tools=metrics.tools,
                    input_tokens=metrics.input_tokens,
                    output_tokens=metrics.output_tokens,
                    cost_estimate=cost,
                    latency_ms=round(metrics.total_ms),
                    first_text_ms=(
                        round(metrics.first_text_ms) if metrics.first_text_ms is not None else None
                    ),
                )
                # Klien yang memutus koneksi membatalkan task; status tetap harus tersimpan.
                with anyio.CancelScope(shield=True):
                    try:
                        await store.finish_turn(claims, record)
                    except StoreError as error:
                        logger.error(json.dumps({'msg': 'store_error', 'error': str(error)}))
                _log_turn(claims, metrics, status, cost, quick_reply=body.quickReplyId is not None)

        return _stream(events())

    return app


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


async def _purge_forever(store: SessionStore, settings: Settings) -> None:
    """Hapus riwayat lebih tua dari masa simpan (kontrak 5.5), sekali saat start lalu berkala."""
    while True:
        try:
            removed = await store.purge(settings.retention_days)
            logger.info(json.dumps({'msg': 'chat_purge', 'sessions_removed': removed}))
        except StoreError as error:
            logger.error(json.dumps({'msg': 'chat_purge_failed', 'error': str(error)}))
        await asyncio.sleep(settings.purge_interval_hours * 3600)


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


app = create_app()
