"""Composition root monolith Tumbass AI.

File ini sengaja tipis: hanya mengorkestrasi lifecycle, middleware CORS, health agregat,
dan mounting router dari masing-masing modul domain (`app/chatbot/`, `app/sentiment/`, dll.).
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.chatbot import (
    ChatbotRuntime,
    Settings,
    create_chatbot_router,
    get_settings,
    register_chatbot_exception_handlers,
)
from app.chatbot.llm.base import LLM
from app.chatbot.nest_client import ComplaintSender, ContextProvider
from app.chatbot.store import SessionStore
from app.forecast import (
    ForecastRuntime,
    ForecastSettings,
    create_forecast_router,
    get_forecast_settings,
)
from app.recommendation import (
    RecommendationSettings,
    create_recommendation_router,
    get_recommendation_settings,
)
from app.sentiment import (
    SentimentRuntime,
    SentimentSettings,
    create_sentiment_router,
    get_sentiment_settings,
)


def create_app(
    settings: Settings | None = None,
    llm: LLM | None = None,
    context_provider: ContextProvider | None = None,
    store: SessionStore | None = None,
    sentiment_settings: SentimentSettings | None = None,
    sentiment_runtime: SentimentRuntime | None = None,
    complaint_sender: ComplaintSender | None = None,
    recommendation_settings: RecommendationSettings | None = None,
    forecast_settings: ForecastSettings | None = None,
    forecast_runtime: ForecastRuntime | None = None,
) -> FastAPI:
    explicit_settings = settings is not None
    settings = settings or get_settings()
    if sentiment_settings is None:
        sentiment_settings = (
            SentimentSettings(_env_file=None, chatbot_service_token=settings.chatbot_service_token)
            if explicit_settings
            else get_sentiment_settings()
        )

    if recommendation_settings is None:
        recommendation_settings = (
            RecommendationSettings(
                _env_file=None, chatbot_service_token=settings.chatbot_service_token
            )
            if explicit_settings
            else get_recommendation_settings()
        )

    if forecast_settings is None:
        forecast_settings = (
            ForecastSettings(_env_file=None, chatbot_service_token=settings.chatbot_service_token)
            if explicit_settings
            else get_forecast_settings()
        )

    chatbot = ChatbotRuntime(
        settings,
        llm=llm,
        context_provider=context_provider,
        store=store,
        complaint_sender=complaint_sender,
    )
    sentiment = sentiment_runtime or SentimentRuntime(sentiment_settings)
    forecast = forecast_runtime or ForecastRuntime(forecast_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await chatbot.startup()
        await sentiment.startup()
        await forecast.startup()
        app.state.store = chatbot.store
        app.state.chatbot_runtime = chatbot
        app.state.sentiment_runtime = sentiment
        app.state.forecast_runtime = forecast
        yield
        await chatbot.shutdown()

    app = FastAPI(title='Tumbass AI', version='0.2.0', lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_origin_regex=settings.cors_origin_regex or None,
        allow_credentials=False,
        allow_methods=['GET', 'POST'],
        allow_headers=['Authorization', 'Content-Type'],
    )
    register_chatbot_exception_handlers(app)

    @app.get('/health')
    async def health() -> dict:
        sentiment_status = sentiment.health()
        forecast_status = forecast.health()
        backend_probe = await chatbot.check_backend_latency()
        llm_probe = await chatbot.check_llm_latency()
        return {
            'status': 'ok',
            'version': app.version,
            'chatbot_enabled': settings.chatbot_enabled,
            'sentiment_ready': sentiment_status.ready,
            'sentiment_model_version': sentiment_status.modelVersion,
            'intent': chatbot.intent.health() if chatbot.intent else None,
            'recommendation_enabled': recommendation_settings.recommendation_enabled,
            'forecast_ready': forecast_status.ready,
            'forecast_model_version': forecast_status.modelVersion,
            'backend_latency_ms': backend_probe.get('latency_ms'),
            'deepseek_latency_ms': llm_probe.get('latency_ms'),
            'backend': backend_probe,
            'deepseek': llm_probe,
        }

    app.include_router(create_chatbot_router(chatbot, settings))
    app.include_router(create_sentiment_router(sentiment, sentiment_settings))
    app.include_router(create_recommendation_router(recommendation_settings))
    app.include_router(create_forecast_router(forecast, forecast_settings))
    return app


app = create_app()
