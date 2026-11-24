"""Modul chatbot pemesanan (modular monolith).

Terisolasi penuh dari modul AI lain (`app/sentiment/`, dll.) agar dapat dijalankan
mandiri melalui `app.chatbot.standalone:app` atau digabung di `app/main.py`.
"""

from app.chatbot.config import Settings, get_settings
from app.chatbot.router import (
    ApiError,
    ChatRequest,
    create_chatbot_router,
    register_chatbot_exception_handlers,
)
from app.chatbot.runtime import ChatbotRuntime
from app.chatbot.standalone import create_chatbot_app

ChatbotSettings = Settings

__all__ = [
    'ApiError',
    'ChatRequest',
    'ChatbotRuntime',
    'ChatbotSettings',
    'Settings',
    'create_chatbot_app',
    'create_chatbot_router',
    'get_settings',
    'register_chatbot_exception_handlers',
]
