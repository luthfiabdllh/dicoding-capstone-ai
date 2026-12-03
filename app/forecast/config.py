"""Konfigurasi mandiri modul forecasting pemakaian bahan."""

from __future__ import annotations

from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ForecastSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore', populate_by_name=True)

    forecast_enabled: bool = True
    # Token khusus forecast; jika kosong, memakai CHATBOT_SERVICE_TOKEN di monolith.
    forecast_service_token: str = ''
    chatbot_service_token: str = ''

    # Batas ukuran permintaan (Nest mengirim riwayat pemakaian per bahan).
    forecast_max_ingredients: int = Field(default=500, ge=1, le=2000)
    forecast_max_history_days: int = Field(default=400, ge=35, le=1000)

    # Folder berisi manifest.json dan model.joblib (dev/test tanpa S3).
    forecast_model_path: str = ''
    forecast_cache_dir: str = '/tmp/tumbass-forecast-models'

    # Artefak diunduh dari S3 saat startup/reload. Kredensial memakai FORECAST_S3_*; bila kosong,
    # dipakai SENTIMENT_S3_* (bucket dan kredensial yang sama dengan model sentimen).
    forecast_s3_endpoint: str = Field(
        default='', validation_alias=AliasChoices('FORECAST_S3_ENDPOINT', 'SENTIMENT_S3_ENDPOINT')
    )
    forecast_s3_region: str = Field(
        default='auto', validation_alias=AliasChoices('FORECAST_S3_REGION', 'SENTIMENT_S3_REGION')
    )
    forecast_s3_bucket: str = Field(
        default='', validation_alias=AliasChoices('FORECAST_S3_BUCKET', 'SENTIMENT_S3_BUCKET')
    )
    forecast_s3_access_key: str = Field(
        default='',
        validation_alias=AliasChoices('FORECAST_S3_ACCESS_KEY', 'SENTIMENT_S3_ACCESS_KEY'),
    )
    forecast_s3_secret_key: str = Field(
        default='',
        validation_alias=AliasChoices('FORECAST_S3_SECRET_KEY', 'SENTIMENT_S3_SECRET_KEY'),
    )
    forecast_s3_latest_key: str = 'forecast/models/latest.json'

    @property
    def effective_service_token(self) -> str:
        return (self.forecast_service_token or self.chatbot_service_token).strip()

    @property
    def s3_configured(self) -> bool:
        return bool(
            self.forecast_s3_bucket.strip()
            and self.forecast_s3_access_key.strip()
            and self.forecast_s3_secret_key.strip()
        )


@lru_cache
def get_forecast_settings() -> ForecastSettings:
    return ForecastSettings()
