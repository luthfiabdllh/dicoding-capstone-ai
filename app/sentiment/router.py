"""Router HTTP internal untuk modul sentimen (dilindungi X-Service-Token)."""

from __future__ import annotations

import hashlib
import hmac

from fastapi import APIRouter, Depends, HTTPException, Request

from app.sentiment.config import SentimentSettings
from app.sentiment.loader import ArtifactError
from app.sentiment.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    PredictRequest,
    PredictResponse,
    ReloadResponse,
)
from app.sentiment.service import ModelUnavailableError, SentimentRuntime


def _safe_equal(left: str, right: str) -> bool:
    left_digest = hashlib.sha256(left.encode('utf-8')).digest()
    right_digest = hashlib.sha256(right.encode('utf-8')).digest()
    return hmac.compare_digest(left_digest, right_digest)


def create_sentiment_router(runtime: SentimentRuntime, settings: SentimentSettings) -> APIRouter:
    router = APIRouter(prefix='/v1/internal/sentiment', tags=['sentiment'])

    def verify_service_token(request: Request) -> None:
        expected = settings.effective_service_token
        provided = request.headers.get('x-service-token', '')
        if not expected or not provided or not _safe_equal(provided, expected):
            raise HTTPException(
                status_code=401,
                detail={'kode': 'UNAUTHORIZED', 'pesan': 'Token layanan tidak valid.'},
            )

    @router.post(
        '/predict',
        response_model=PredictResponse,
        dependencies=[Depends(verify_service_token)],
    )
    async def predict(body: PredictRequest) -> PredictResponse:
        text = body.text.strip()
        if not text or len(text) > settings.sentiment_max_text_length:
            raise HTTPException(
                status_code=422,
                detail={
                    'kode': 'INVALID_REQUEST',
                    'pesan': f'Teks ulasan harus 1..{settings.sentiment_max_text_length} karakter.',
                },
            )
        try:
            return await runtime.predict(text, tenant_id=body.tenantId, review_id=body.reviewId)
        except ModelUnavailableError as exc:
            raise HTTPException(
                status_code=503,
                detail={'kode': 'MODEL_UNAVAILABLE', 'pesan': str(exc)},
            ) from exc

    @router.post(
        '/predict-batch',
        response_model=BatchPredictResponse,
        dependencies=[Depends(verify_service_token)],
    )
    async def predict_batch(body: BatchPredictRequest) -> BatchPredictResponse:
        if len(body.items) > settings.sentiment_max_batch_size:
            raise HTTPException(
                status_code=422,
                detail={
                    'kode': 'INVALID_REQUEST',
                    'pesan': f'Maksimal {settings.sentiment_max_batch_size} item per batch.',
                },
            )
        for item in body.items:
            trimmed = item.text.strip()
            if not trimmed or len(trimmed) > settings.sentiment_max_text_length:
                raise HTTPException(
                    status_code=422,
                    detail={
                        'kode': 'INVALID_REQUEST',
                        'pesan': (
                            f'Teks ulasan harus 1..{settings.sentiment_max_text_length} karakter.'
                        ),
                    },
                )
        try:
            results = await runtime.predict_batch(body.items)
        except ModelUnavailableError as exc:
            raise HTTPException(
                status_code=503,
                detail={'kode': 'MODEL_UNAVAILABLE', 'pesan': str(exc)},
            ) from exc
        return BatchPredictResponse(results=results)

    @router.post(
        '/reload',
        response_model=ReloadResponse,
        dependencies=[Depends(verify_service_token)],
    )
    async def reload_model() -> ReloadResponse:
        try:
            loaded = await runtime.reload()
        except (ArtifactError, ModelUnavailableError) as exc:
            raise HTTPException(
                status_code=503,
                detail={'kode': 'MODEL_UNAVAILABLE', 'pesan': str(exc)},
            ) from exc
        return ReloadResponse(
            status='reloaded',
            modelVersion=loaded.manifest.model_version,
            source=loaded.source,
        )

    return router
