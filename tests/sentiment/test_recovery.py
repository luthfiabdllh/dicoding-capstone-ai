"""The same text can be scored after restoring an unavailable local model."""

import shutil

from fastapi.testclient import TestClient

from app.sentiment import SentimentSettings, create_sentiment_app
from tests.sentiment.test_sentiment import trained_artifact_dir  # noqa: F401


def test_recover_unavailable_model(tmp_path, trained_artifact_dir):  # noqa: F811
    model_dir = tmp_path / 'model'
    settings = SentimentSettings(
        _env_file=None,
        sentiment_service_token='local-test',
        sentiment_s3_bucket='',
        sentiment_model_path=str(model_dir),
    )
    with TestClient(create_sentiment_app(settings)) as client:
        headers = {'X-Service-Token': 'local-test'}
        route = '/v1/internal/sentiment'
        payload = {'text': 'Makanannya enak dan pelayanannya ramah.'}
        failed = client.post(route + '/predict', headers=headers, json=payload)
        assert failed.status_code == 503
        assert failed.json()['detail']['kode'] == 'MODEL_UNAVAILABLE'
        shutil.copytree(trained_artifact_dir, model_dir)
        assert client.post(route + '/reload', headers=headers).status_code == 200
        assert client.get('/health').json()['sentiment_ready'] is True
        scored = client.post(route + '/predict', headers=headers, json=payload)
        assert scored.status_code == 200
        assert scored.json()['label'] == 'positive'
