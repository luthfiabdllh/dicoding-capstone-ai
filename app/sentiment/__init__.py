"""Modul sentimen ulasan pelanggan (modular monolith).

Paket ini sengaja terisolasi penuh dari modul chatbot agar dapat diekstrak
menjadi layanan mandiri dengan effort minimal (lihat `app/sentiment/standalone.py`).
"""

from app.sentiment.config import SentimentSettings, get_sentiment_settings
from app.sentiment.features import FEATURE_SCHEMA_VERSION, build_m6_pipeline
from app.sentiment.loader import ArtifactError, LoadedModel
from app.sentiment.router import create_sentiment_router
from app.sentiment.service import ModelUnavailableError, SentimentRuntime
from app.sentiment.standalone import create_sentiment_app

__all__ = [
    'ArtifactError',
    'FEATURE_SCHEMA_VERSION',
    'LoadedModel',
    'ModelUnavailableError',
    'SentimentRuntime',
    'SentimentSettings',
    'build_m6_pipeline',
    'create_sentiment_app',
    'create_sentiment_router',
    'get_sentiment_settings',
]
