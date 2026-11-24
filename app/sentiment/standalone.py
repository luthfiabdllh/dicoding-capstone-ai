"""Entry point mandiri jika modul sentimen diekstrak menjadi microservice sendiri.

Jalankan mandiri:
    uvicorn app.sentiment.standalone:app --host 0.0.0.0 --port 8001
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.sentiment.config import SentimentSettings, get_sentiment_settings
from app.sentiment.loader import ArtifactLoader, LoadedModel
from app.sentiment.router import create_sentiment_router
from app.sentiment.service import SentimentRuntime


def create_sentiment_app(
    settings: SentimentSettings | None = None,
    *,
    loader: ArtifactLoader | None = None,
    initial_model: LoadedModel | None = None,
) -> FastAPI:
    settings = settings or get_sentiment_settings()
    runtime = SentimentRuntime(settings, loader=loader, initial_model=initial_model)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await runtime.startup()
        yield

    app = FastAPI(title='Tumbass Sentiment Service', version='1.0.0', lifespan=lifespan)
    app.state.sentiment_runtime = runtime

    @app.get('/health')
    async def health() -> dict:
        status = runtime.health()
        return {
            'status': 'ok',
            'version': app.version,
            'sentiment_ready': status.ready,
            'sentiment_model_version': status.modelVersion,
        }

    app.include_router(create_sentiment_router(runtime, settings))
    return app


app = create_sentiment_app()
