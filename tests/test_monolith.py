"""Uji composition root monolith dan isolasi standalone entrypoint masing-masing modul."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.chatbot import Settings, create_chatbot_app
from app.chatbot.llm.fake import FakeLLM, Step
from app.main import create_app
from app.sentiment import SentimentRuntime, SentimentSettings, create_sentiment_app
from tests.conftest import PUBLIC_KEY, load_context


class _FakeContext:
    async def get_context(self, _claims):
        return load_context()


def test_chatbot_standalone_app_exposes_only_chatbot_routes():
    settings = Settings(_env_file=None, chat_session_public_key=PUBLIC_KEY, llm_provider='fake')
    app = create_chatbot_app(
        settings,
        llm=FakeLLM([Step(text='Halo!')]),
        context_provider=_FakeContext(),
    )
    paths = set(app.openapi()['paths'].keys())
    assert '/v1/chat/messages' in paths
    assert '/v1/chat/history' in paths
    assert '/v1/internal/sentiment/predict' not in paths

    with TestClient(app) as client:
        res = client.get('/health')
        assert res.status_code == 200
        assert res.json()['status'] == 'ok'
        assert res.json()['chatbot_enabled'] is True


def test_sentiment_standalone_app_exposes_only_sentiment_routes():
    settings = SentimentSettings(
        _env_file=None, sentiment_service_token='tok', sentiment_model_path=''
    )
    app = create_sentiment_app(settings)
    paths = set(app.openapi()['paths'].keys())
    assert '/v1/internal/sentiment/predict' in paths
    assert '/v1/chat/messages' not in paths


def test_monolith_exposes_both_modules_and_aggregate_health():
    chat_settings = Settings(
        _env_file=None,
        chat_session_public_key=PUBLIC_KEY,
        chatbot_service_token='svc-token',
        llm_provider='fake',
    )
    sentiment_settings = SentimentSettings(
        _env_file=None,
        sentiment_service_token='svc-token',
        sentiment_model_path='',
    )
    app = create_app(
        chat_settings,
        llm=FakeLLM([Step(text='Halo!')]),
        context_provider=_FakeContext(),
        sentiment_settings=sentiment_settings,
        sentiment_runtime=SentimentRuntime(sentiment_settings),
    )
    paths = set(app.openapi()['paths'].keys())
    assert '/v1/chat/messages' in paths
    assert '/v1/internal/sentiment/predict' in paths

    with TestClient(app) as client:
        res = client.get('/health')
        assert res.status_code == 200
        body = res.json()
        assert body['status'] == 'ok'
        assert body['chatbot_enabled'] is True
        assert body['sentiment_ready'] is False
