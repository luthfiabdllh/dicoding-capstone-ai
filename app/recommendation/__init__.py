"""Modul rekomendasi menu (modular monolith, rencana-rekomendasi.md).

Tanpa status dan tanpa dependensi ML: Nest mengirim katalog, kurasi, dan statistik
pesanan; modul ini hanya menyusun peringkat. Terisolasi dari modul lain agar dapat
dijalankan mandiri lewat `app.recommendation.standalone:app`.
"""

from app.recommendation.config import RecommendationSettings, get_recommendation_settings
from app.recommendation.router import create_recommendation_router
from app.recommendation.standalone import create_recommendation_app

__all__ = [
    'RecommendationSettings',
    'create_recommendation_app',
    'create_recommendation_router',
    'get_recommendation_settings',
]
