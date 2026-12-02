"""Entry point mandiri bila modul rekomendasi diekstrak menjadi layanan sendiri.

Jalankan mandiri:
    uvicorn app.recommendation.standalone:app --host 0.0.0.0 --port 8002
"""

from __future__ import annotations

from fastapi import FastAPI

from app.recommendation.config import RecommendationSettings, get_recommendation_settings
from app.recommendation.router import create_recommendation_router


def create_recommendation_app(settings: RecommendationSettings | None = None) -> FastAPI:
    settings = settings or get_recommendation_settings()
    app = FastAPI(title='Tumbass Recommendation Service', version='1.0.0')

    @app.get('/health')
    async def health() -> dict:
        return {
            'status': 'ok',
            'version': app.version,
            'recommendation_enabled': settings.recommendation_enabled,
        }

    app.include_router(create_recommendation_router(settings))
    return app


app = create_recommendation_app()
