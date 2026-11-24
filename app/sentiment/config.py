"""Konfigurasi mandiri untuk modul sentimen."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class SentimentSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')

    sentiment_enabled: bool = True
    # Token khusus sentimen; jika kosong, fallback ke CHATBOT_SERVICE_TOKEN di monolith.
    sentiment_service_token: str = ''
    chatbot_service_token: str = ''

    sentiment_max_text_length: int = Field(default=2000, ge=50, le=10000)
    sentiment_max_batch_size: int = Field(default=100, ge=1, le=500)

    # Path lokal direktori berisi manifest.json & model.joblib (dev/test tanpa S3).
    sentiment_model_path: str = ''
    sentiment_cache_dir: str = '/tmp/tumbass-sentiment-models'

    # Konfigurasi S3 untuk mengunduh artefak model saat startup / reload.
    sentiment_s3_endpoint: str = ''
    sentiment_s3_region: str = 'auto'
    sentiment_s3_bucket: str = ''
    sentiment_s3_access_key: str = ''
    sentiment_s3_secret_key: str = ''
    sentiment_s3_latest_key: str = 'sentiment/models/latest.json'

    @property
    def effective_service_token(self) -> str:
        return (self.sentiment_service_token or self.chatbot_service_token).strip()

    @property
    def s3_configured(self) -> bool:
        return bool(
            self.sentiment_s3_bucket.strip()
            and self.sentiment_s3_access_key.strip()
            and self.sentiment_s3_secret_key.strip()
        )


@lru_cache
def get_sentiment_settings() -> SentimentSettings:
    return SentimentSettings()
