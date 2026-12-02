"""Lifecycle runtime modul chatbot: klien Nest, LLM, store sesi, dan purge berkala."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Coroutine
from contextlib import suppress
from typing import Any

import httpx

from app.chatbot.config import Settings
from app.chatbot.intent_service import IntentLabeler
from app.chatbot.llm.base import LLM
from app.chatbot.llm.factory import create_llm
from app.chatbot.nest_client import (
    ComplaintSender,
    ContextProvider,
    NestComplaintSender,
    NestContextProvider,
    NestRecommender,
)
from app.chatbot.store import InMemorySessionStore, SessionStore, StoreError
from app.core.logging import configure_json_logger

logger = configure_json_logger('chatbot')


class ChatbotRuntime:
    """Mengelola resource stateful modul chatbot selama siklus hidup aplikasi."""

    def __init__(
        self,
        settings: Settings,
        *,
        llm: LLM | None = None,
        context_provider: ContextProvider | None = None,
        store: SessionStore | None = None,
        intent: IntentLabeler | None = None,
        complaint_sender: ComplaintSender | None = None,
    ):
        self.settings = settings
        self.llm: LLM | None = llm
        self.context: ContextProvider | None = context_provider
        self.store: SessionStore | None = store
        self._client: httpx.AsyncClient | None = None
        self._engine = None
        self._purge_task: asyncio.Task[None] | None = None
        self.intent: IntentLabeler | None = intent
        self.complaints: ComplaintSender | None = complaint_sender
        # Hanya bila klien Nest dibuat runtime (tes dan evals memakai logika terlaris).
        self.recommender: NestRecommender | None = None
        # Tugas latar setelah giliran (pelabelan intent); disimpan agar tidak dibuang GC.
        self._background: set[asyncio.Task[None]] = set()

    async def startup(self) -> None:
        if self.context is None:
            self._client = httpx.AsyncClient(
                base_url=self.settings.nest_url,
                timeout=self.settings.nest_timeout_seconds,
            )
            self.context = NestContextProvider(self._client, self.settings.chatbot_service_token)
        if self._client is not None:
            self.recommender = NestRecommender(self._client, self.settings.chatbot_service_token)
        if self.complaints is None and self._client is not None:
            self.complaints = NestComplaintSender(self._client, self.settings.chatbot_service_token)
        if self.llm is None:
            self.llm = create_llm(self.settings)
        if self.store is None:
            if self.settings.database_url:
                from app.chatbot.db import PostgresSessionStore, create_engine

                self._engine = create_engine(self.settings.database_url)
                self.store = PostgresSessionStore(self._engine)
            else:
                logger.warning('DATABASE_URL kosong: riwayat chat disimpan di memori proses.')
                self.store = InMemorySessionStore()
        if self.intent is None:
            self.intent = IntentLabeler(self.settings, self.llm)
        await self.intent.startup()
        self._purge_task = asyncio.create_task(_purge_forever(self.store, self.settings))

    def run_in_background(self, work: Coroutine[Any, Any, None]) -> None:
        task = asyncio.create_task(work)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def drain_background(self, timeout: float = 5.0) -> None:
        """Tunggu tugas latar selesai (shutdown dan tes); sisanya dibatalkan."""
        if not self._background:
            return
        _, pending = await asyncio.wait(set(self._background), timeout=timeout)
        for task in pending:
            task.cancel()

    async def shutdown(self) -> None:
        await self.drain_background()
        if self._purge_task is not None:
            self._purge_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._purge_task
            self._purge_task = None
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None

    async def check_backend_latency(self) -> dict:
        import time

        nest_url = self.settings.nest_url.rstrip('/')
        if not nest_url:
            return {'status': 'disabled'}

        started_at = time.perf_counter()
        try:
            client = self._client
            if client is None or client.is_closed:
                async with httpx.AsyncClient(timeout=2.0) as temp_client:
                    res = await temp_client.get(f'{nest_url}/api/v1/health/ping')
            else:
                res = await client.get('/api/v1/health/ping', timeout=2.0)
            elapsed_ms = round((time.perf_counter() - started_at) * 1000)
            if res.is_success:
                return {'status': 'up', 'latency_ms': elapsed_ms}
            return {'status': 'down', 'latency_ms': elapsed_ms, 'error': f'HTTP_{res.status_code}'}
        except Exception as error:
            elapsed_ms = round((time.perf_counter() - started_at) * 1000)
            return {'status': 'down', 'latency_ms': elapsed_ms, 'error': str(error)}

    async def check_llm_latency(self) -> dict:
        if self.llm is None or not hasattr(self.llm, 'ping'):
            return {'status': 'disabled'}
        try:
            return await self.llm.ping()
        except Exception as error:
            return {'status': 'down', 'error': str(error)}


async def _purge_forever(store: SessionStore, settings: Settings) -> None:
    """Hapus riwayat lebih tua dari masa simpan (kontrak 5.5), sekali saat start lalu berkala."""
    while True:
        try:
            removed = await store.purge(settings.retention_days)
            reviews = await store.purge_reviews(settings.intent_review_retention_days)
            logger.info(
                json.dumps(
                    {'msg': 'chat_purge', 'sessions_removed': removed, 'reviews_removed': reviews}
                )
            )
        except StoreError as error:
            logger.error(json.dumps({'msg': 'chat_purge_failed', 'error': str(error)}))
        await asyncio.sleep(settings.purge_interval_hours * 3600)
