"""Entry point mandiri jika modul chatbot diekstrak menjadi microservice sendiri.

Jalankan mandiri:
    uvicorn app.chatbot.standalone:app --host 0.0.0.0 --port 8002
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.chatbot.config import Settings, get_settings
from app.chatbot.llm.base import LLM
from app.chatbot.nest_client import ContextProvider
from app.chatbot.router import create_chatbot_router, register_chatbot_exception_handlers
from app.chatbot.runtime import ChatbotRuntime
from app.chatbot.store import SessionStore


def create_chatbot_app(
    settings: Settings | None = None,
    *,
    llm: LLM | None = None,
    context_provider: ContextProvider | None = None,
    store: SessionStore | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    runtime = ChatbotRuntime(
        settings,
        llm=llm,
        context_provider=context_provider,
        store=store,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await runtime.startup()
        app.state.store = runtime.store
        app.state.chatbot_runtime = runtime
        yield
        await runtime.shutdown()

    app = FastAPI(title='Tumbass Chatbot Service', version='0.2.0', lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_origin_regex=settings.cors_origin_regex or None,
        allow_credentials=False,
        allow_methods=['GET', 'POST'],
        allow_headers=['Authorization', 'Content-Type'],
    )
    register_chatbot_exception_handlers(app)

    @app.get('/health')
    async def health() -> dict:
        return {'status': 'ok', 'version': app.version, 'chatbot_enabled': settings.chatbot_enabled}

    app.include_router(create_chatbot_router(runtime, settings))
    return app


app = create_chatbot_app()
