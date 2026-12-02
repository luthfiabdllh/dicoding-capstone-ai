"""Konfigurasi mandiri modul rekomendasi menu."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RecommendationSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')

    recommendation_enabled: bool = True
    # Token khusus rekomendasi; jika kosong, memakai CHATBOT_SERVICE_TOKEN di monolith.
    recommendation_service_token: str = ''
    chatbot_service_token: str = ''
    recommendation_max_catalog: int = Field(default=1000, ge=1, le=5000)

    @property
    def effective_service_token(self) -> str:
        return (self.recommendation_service_token or self.chatbot_service_token).strip()


@lru_cache
def get_recommendation_settings() -> RecommendationSettings:
    return RecommendationSettings()
