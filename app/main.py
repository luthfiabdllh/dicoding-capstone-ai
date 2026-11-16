"""Endpoint percakapan (kontrak-chatbot.md 5.1-5.2)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.agent import TurnMetrics, run_turn
from app.auth import ChatAuthError, ChatClaims, verify_chat_token
from app.cart import MAX_LINES, CartLine
from app.catalog import Catalog
from app.config import Settings, get_settings
from app.llm.base import LLM
from app.llm.factory import create_llm
from app.nest_client import ContextProvider, NestContextProvider, UpstreamError
from app.store import InMemorySessionStore

HEARTBEAT_SECONDS = 15.0
logger = logging.getLogger('chatbot')


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    cart: list[CartLine] = Field(default_factory=list, max_length=MAX_LINES)
    quickReplyId: str | None = Field(default=None, max_length=20)
    clientMessageId: uuid.UUID


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


class IpRateLimiter:
    """Batas per IP per menit di memori proses; cukup untuk satu container MVP."""

    def __init__(self, limit: int, window_seconds: float = 60.0):
        self.limit, self.window = limit, window_seconds
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        hits = self.hits[key]
        while hits and now - hits[0] > self.window:
            hits.popleft()
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        return True


def create_app(
    settings: Settings | None = None,
    llm: LLM | None = None,
    context_provider: ContextProvider | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    store = InMemorySessionStore()
    limiter = IpRateLimiter(settings.max_messages_per_ip_per_minute)
    resources: dict = {'llm': llm, 'context': context_provider}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        client = None
        if resources['context'] is None:
            client = httpx.AsyncClient(
                base_url=settings.nest_url, timeout=settings.nest_timeout_seconds
            )
            resources['context'] = NestContextProvider(client, settings.chatbot_service_token)
        if resources['llm'] is None:
            resources['llm'] = create_llm(settings)
        yield
        if client:
            await client.aclose()

    app = FastAPI(title='Tumbass AI', version='0.1.0', lifespan=lifespan)
    app.state.store = store
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=['GET', 'POST'],
        allow_headers=['Authorization', 'Content-Type'],
    )

    @app.exception_handler(ApiError)
    async def api_error(_: Request, error: ApiError) -> JSONResponse:
        return JSONResponse({'kode': error.code, 'pesan': error.message}, status_code=error.status)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, __: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            {'kode': 'INVALID_REQUEST', 'pesan': 'Permintaan tidak valid.'}, status_code=422
        )

    def authenticate(request: Request) -> ChatClaims:
        if not settings.chatbot_enabled:
            raise ApiError(403, 'CHATBOT_DISABLED', 'Chatbot sedang dinonaktifkan.')
        header = request.headers.get('authorization', '')
        token = header[7:].strip() if header.lower().startswith('bearer ') else ''
        try:
            return verify_chat_token(token, settings.chat_session_public_key)
        except ChatAuthError as error:
            status = 403 if error.code == 'CHATBOT_DISABLED' else 401
            raise ApiError(status, error.code, error.message) from error

    @app.get('/health')
    async def health() -> dict:
        return {'status': 'ok', 'version': app.version}

    @app.get('/v1/chat/history')
    async def history(request: Request) -> dict:
        session = store.get(authenticate(request))
        return {
            'pesan': [
                {
                    'peran': 'pengguna' if entry['role'] == 'user' else 'asisten',
                    'teks': entry['content'],
                    'kartu': entry['cards'],
                }
                for entry in session.history
            ]
        }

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
        session = store.get(claims)
        client_message_id = str(body.clientMessageId)
        replay = session.completed_turns.get(client_message_id)
        if replay is not None:
            # Retry pesan yang sama: kirim ulang hasil tersimpan tanpa memanggil LLM.
            return _stream(_replay(replay))
        if session.active_turn:
            raise ApiError(409, 'TURN_IN_PROGRESS', 'Tunggu balasan sebelumnya selesai.')
        client_ip = request.client.host if request.client else 'unknown'
        if session.message_count >= settings.max_messages_per_session or not limiter.allow(
            client_ip
        ):
            raise ApiError(429, 'RATE_LIMITED', 'Terlalu banyak pesan. Coba lagi sebentar lagi.')
        try:
            context = await resources['context'].get_context(claims)
        except ChatAuthError as error:
            status = 403 if error.code == 'CHATBOT_DISABLED' else 401
            raise ApiError(status, error.code, error.message) from error
        except UpstreamError as error:
            raise ApiError(
                503, 'UPSTREAM_UNAVAILABLE', 'Asisten sedang tidak tersedia. Pesan lewat menu, ya.'
            ) from error

        session.active_turn = True
        session.message_count += 1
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
            finished = False
            try:
                async for item in source:
                    recorded.append(item)
                    finished = item['event'] in {'selesai', 'galat'}
                    yield item
            finally:
                session.active_turn = False
                if finished and recorded[-1]['event'] == 'selesai':
                    session.remember_turn(client_message_id, recorded)
                _log_turn(claims, metrics, 'completed' if finished else 'aborted')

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
        # Klien memutus koneksi: batalkan panggilan LLM yang sedang berjalan.
        pending.cancel()
        with suppress(asyncio.CancelledError, StopAsyncIteration):
            await pending
        if hasattr(iterator, 'aclose'):
            await iterator.aclose()


def _log_turn(claims: ChatClaims, metrics: TurnMetrics, status: str) -> None:
    # Tanpa isi pesan: hanya angka untuk pemantauan biaya, latensi, dan galat (PRD bagian 9).
    logger.info(
        json.dumps(
            {
                'msg': 'chat_turn',
                'status': status,
                'tenant_id': claims.tenant_id,
                'session_id': claims.session_id,
                'llm_calls': metrics.llm_calls,
                'input_tokens': metrics.input_tokens,
                'output_tokens': metrics.output_tokens,
                'tools': metrics.tools,
                'first_text_ms': round(metrics.first_text_ms or 0),
                'total_ms': round(metrics.total_ms),
                'error': metrics.error,
            }
        )
    )


app = create_app()
