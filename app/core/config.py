"""Konfigurasi dasar untuk composition root monolith."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')

    app_version: str = '0.2.0'
    cors_origins: list[str] = Field(default_factory=lambda: ['http://www.tumbass.localhost:5173'])
    cors_origin_regex: str = ''


@lru_cache
def get_app_settings() -> AppSettings:
    return AppSettings()
