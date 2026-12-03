"""Modul forecasting pemakaian bahan dan saran stok (modular monolith).

Terisolasi dari modul lain agar dapat diekstrak menjadi layanan mandiri
(lihat `app/forecast/standalone.py`). Nest mengirim riwayat pemakaian; layanan tanpa status.
"""

from app.forecast.config import ForecastSettings, get_forecast_settings
from app.forecast.features import FEATURE_SCHEMA_VERSION
from app.forecast.loader import ArtifactError, LoadedForecastModel
from app.forecast.router import create_forecast_router
from app.forecast.service import ForecastRuntime, ModelUnavailableError
from app.forecast.standalone import create_forecast_app

__all__ = [
    'ArtifactError',
    'FEATURE_SCHEMA_VERSION',
    'ForecastRuntime',
    'ForecastSettings',
    'LoadedForecastModel',
    'ModelUnavailableError',
    'create_forecast_app',
    'create_forecast_router',
    'get_forecast_settings',
]
