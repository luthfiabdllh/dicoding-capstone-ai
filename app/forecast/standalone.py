"""Entry point mandiri bila modul forecast diekstrak menjadi layanan sendiri.

Jalankan mandiri:
    uvicorn app.forecast.standalone:app --host 0.0.0.0 --port 8003
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.forecast.config import ForecastSettings, get_forecast_settings
from app.forecast.loader import ArtifactLoader, LoadedForecastModel
from app.forecast.router import create_forecast_router
from app.forecast.service import ForecastRuntime


def create_forecast_app(
    settings: ForecastSettings | None = None,
    *,
    loader: ArtifactLoader | None = None,
    initial_model: LoadedForecastModel | None = None,
) -> FastAPI:
    settings = settings or get_forecast_settings()
    runtime = ForecastRuntime(settings, loader=loader, initial_model=initial_model)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await runtime.startup()
        yield

    app = FastAPI(title='Tumbass Forecast Service', version='1.0.0', lifespan=lifespan)
    app.state.forecast_runtime = runtime

    @app.get('/health')
    async def health() -> dict:
        status = runtime.health()
        return {
            'status': 'ok',
            'version': app.version,
            'forecast_ready': status.ready,
            'forecast_model_version': status.modelVersion,
        }

    app.include_router(create_forecast_router(runtime, settings))
    return app


app = create_forecast_app()
