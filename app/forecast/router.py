"""Router HTTP internal modul forecasting (dilindungi X-Service-Token)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from app.core.security import safe_token_equal
from app.forecast.config import ForecastSettings
from app.forecast.loader import ArtifactError
from app.forecast.schemas import (
    ForecastRequest,
    ForecastResponse,
    ReloadResponse,
    StockAdviceResponse,
)
from app.forecast.service import ForecastRuntime, InvalidForecastRequest, ModelUnavailableError


def create_forecast_router(runtime: ForecastRuntime, settings: ForecastSettings) -> APIRouter:
    router = APIRouter(prefix='/v1/internal/forecast', tags=['forecast'])

    def verify_service_token(request: Request) -> None:
        expected = settings.effective_service_token
        provided = request.headers.get('x-service-token', '')
        if not expected or not provided or not safe_token_equal(provided, expected):
            raise HTTPException(
                status_code=401,
                detail={'kode': 'UNAUTHORIZED', 'pesan': 'Token layanan tidak valid.'},
            )

    def check_size(body: ForecastRequest) -> None:
        if len(body.ingredients) > settings.forecast_max_ingredients:
            raise HTTPException(
                status_code=422,
                detail={
                    'kode': 'INVALID_REQUEST',
                    'pesan': f'Maksimal {settings.forecast_max_ingredients} bahan per permintaan.',
                },
            )

    def invalid(error: InvalidForecastRequest) -> HTTPException:
        return HTTPException(
            status_code=422, detail={'kode': 'INVALID_REQUEST', 'pesan': str(error)}
        )

    def unavailable(error: Exception) -> HTTPException:
        return HTTPException(
            status_code=503, detail={'kode': 'MODEL_UNAVAILABLE', 'pesan': str(error)}
        )

    @router.post(
        '/predict', response_model=ForecastResponse, dependencies=[Depends(verify_service_token)]
    )
    async def predict(body: ForecastRequest) -> ForecastResponse:
        check_size(body)
        try:
            return await runtime.predict(body)
        except ModelUnavailableError as error:
            raise unavailable(error) from error
        except InvalidForecastRequest as error:
            raise invalid(error) from error

    @router.post(
        '/stock-advice',
        response_model=StockAdviceResponse,
        dependencies=[Depends(verify_service_token)],
    )
    async def stock_advice(body: ForecastRequest) -> StockAdviceResponse:
        check_size(body)
        try:
            return await runtime.advise(body)
        except ModelUnavailableError as error:
            raise unavailable(error) from error
        except InvalidForecastRequest as error:
            raise invalid(error) from error

    @router.post(
        '/reload', response_model=ReloadResponse, dependencies=[Depends(verify_service_token)]
    )
    async def reload_model() -> ReloadResponse:
        try:
            loaded = await runtime.reload()
        except (ArtifactError, ModelUnavailableError) as error:
            raise unavailable(error) from error
        return ReloadResponse(
            status='reloaded', modelVersion=loaded.manifest.model_version, source=loaded.source
        )

    return router
