"""Router HTTP internal modul rekomendasi (dilindungi X-Service-Token)."""

from __future__ import annotations

import json
import time
from collections import Counter

from fastapi import APIRouter, Depends, HTTPException, Request

from app.core.logging import configure_json_logger
from app.core.security import safe_token_equal
from app.recommendation.config import RecommendationSettings
from app.recommendation.schemas import RecommendRequest, RecommendResponse
from app.recommendation.service import recommend

logger = configure_json_logger('recommendation')


def create_recommendation_router(settings: RecommendationSettings) -> APIRouter:
    router = APIRouter(prefix='/v1/internal/recommendation', tags=['recommendation'])

    def verify_service_token(request: Request) -> None:
        expected = settings.effective_service_token
        provided = request.headers.get('x-service-token', '')
        if not expected or not provided or not safe_token_equal(provided, expected):
            raise HTTPException(
                status_code=401,
                detail={'kode': 'UNAUTHORIZED', 'pesan': 'Token layanan tidak valid.'},
            )

    @router.post(
        '/recommend',
        response_model=RecommendResponse,
        dependencies=[Depends(verify_service_token)],
    )
    async def recommend_menu(body: RecommendRequest) -> RecommendResponse:
        if not settings.recommendation_enabled:
            raise HTTPException(
                status_code=503,
                detail={'kode': 'RECOMMENDATION_DISABLED', 'pesan': 'Rekomendasi dinonaktifkan.'},
            )
        if len(body.catalog) > settings.recommendation_max_catalog:
            raise HTTPException(
                status_code=422,
                detail={'kode': 'INVALID_REQUEST', 'pesan': 'Katalog terlalu besar.'},
            )
        started = time.perf_counter()
        items = recommend(body)
        # Tanpa isi keranjang: hanya jumlah dan sumber untuk pemantauan.
        logger.info(
            json.dumps(
                {
                    'msg': 'recommendation',
                    'tenant_id': body.tenantId,
                    'surface': body.surface,
                    'cart_size': len(body.cart),
                    'catalog_size': len(body.catalog),
                    'co_purchase': body.coPurchase.active,
                    'sources': dict(Counter(item.source for item in items)),
                    'latency_ms': round((time.perf_counter() - started) * 1000, 2),
                }
            )
        )
        return RecommendResponse(items=items)

    return router
