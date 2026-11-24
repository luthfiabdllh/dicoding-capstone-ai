"""Unit & integration tests untuk modul sentimen (modular monolith)."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from app.chatbot.config import Settings
from app.chatbot.llm.fake import FakeLLM, Step
from app.main import create_app
from app.sentiment import (
    FEATURE_SCHEMA_VERSION,
    ArtifactError,
    SentimentRuntime,
    SentimentSettings,
    build_m6_pipeline,
    create_sentiment_app,
)
from app.sentiment.dataset import generate_synthetic_corpus
from app.sentiment.features import lex, negtag, normalize_text
from app.sentiment.loader import (
    ArtifactLoader,
    current_sklearn_version,
    sha256_file,
    verify_and_load_local,
)
from app.sentiment.schemas import ModelManifest, NeutralBand
from tests.conftest import PUBLIC_KEY, load_context


class FakeContext:
    async def get_context(self, _claims):
        return load_context()


class FakeS3Client:
    def __init__(self, objects: dict[str, bytes]):
        self.objects = objects

    def get_object(self, *, Bucket: str, Key: str):  # noqa: N803
        if Key not in self.objects:
            raise KeyError(f'NoSuchKey: {Bucket}/{Key}')
        return {'Body': io.BytesIO(self.objects[Key])}


@pytest.fixture(scope='module')
def trained_artifact_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp('sentiment-artifact')
    x_train, y_train = generate_synthetic_corpus(1200, seed=7)
    model = build_m6_pipeline(c=2.0, calibrated=False)
    model.fit(x_train, y_train)

    model_path = out_dir / 'model.joblib'
    joblib.dump(model, model_path, compress=3)
    manifest = ModelManifest(
        model_version='m6-test-1.0.0',
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        sklearn_version=current_sklearn_version(),
        model_key='sentiment/models/m6-test-1.0.0/model.joblib',
        sha256=sha256_file(model_path),
        neutral_band=NeutralBand(low=0.40, high=0.60),
    )
    (out_dir / 'manifest.json').write_text(manifest.model_dump_json(indent=2), encoding='utf-8')
    return out_dir


def test_feature_hardening_normalization_and_clause_negation():
    assert 'nggak enak banget' in normalize_text('gaenak bgtt')
    assert 'tokposemoji' in normalize_text('10/10 👍')
    assert 'toknegemoji' in normalize_text('1/5 😡')

    # Negasi berhenti di tanda baca & kata sambung kontras.
    tagged = negtag('nggak lama, tapi dingin')
    assert 'n_lama' in tagged
    assert 'n_dingin' not in tagged

    # Lookback 2 kata menangkap "tidak terlalu enak" & "nggak begitu ramah".
    assert lex('tidak terlalu enak') < 0
    assert lex('nggak begitu ramah') < 0
    assert lex('nggak mengecewakan sama sekali') > 0


def test_loader_rejects_sha256_mismatch(trained_artifact_dir: Path, tmp_path: Path):
    manifest_data = json.loads((trained_artifact_dir / 'manifest.json').read_text(encoding='utf-8'))
    manifest_data['sha256'] = '0' * 64
    bad_manifest = tmp_path / 'manifest.json'
    bad_manifest.write_text(json.dumps(manifest_data), encoding='utf-8')

    with pytest.raises(ArtifactError, match='SHA-256'):
        verify_and_load_local(
            bad_manifest,
            trained_artifact_dir / 'model.joblib',
            source='test',
        )


def test_loader_rejects_schema_version_mismatch(trained_artifact_dir: Path, tmp_path: Path):
    manifest_data = json.loads((trained_artifact_dir / 'manifest.json').read_text(encoding='utf-8'))
    manifest_data['feature_schema_version'] = '999'
    bad_manifest = tmp_path / 'manifest.json'
    bad_manifest.write_text(json.dumps(manifest_data), encoding='utf-8')

    with pytest.raises(ArtifactError, match='skema fitur'):
        verify_and_load_local(
            bad_manifest,
            trained_artifact_dir / 'model.joblib',
            source='test',
        )


def test_s3_loader_downloads_verifies_and_caches(trained_artifact_dir: Path, tmp_path: Path):
    manifest_bytes = (trained_artifact_dir / 'manifest.json').read_bytes()
    model_bytes = (trained_artifact_dir / 'model.joblib').read_bytes()
    latest_bytes = json.dumps(
        {
            'version': 'm6-test-1.0.0',
            'manifestKey': 'sentiment/models/m6-test-1.0.0/manifest.json',
        }
    ).encode('utf-8')

    s3 = FakeS3Client(
        {
            'sentiment/models/latest.json': latest_bytes,
            'sentiment/models/m6-test-1.0.0/manifest.json': manifest_bytes,
            'sentiment/models/m6-test-1.0.0/model.joblib': model_bytes,
        }
    )
    settings = SentimentSettings(
        _env_file=None,
        sentiment_cache_dir=str(tmp_path / 'cache'),
        sentiment_s3_bucket='tumbass-models',
        sentiment_s3_access_key='key',
        sentiment_s3_secret_key='secret',
    )
    loaded = ArtifactLoader(settings, s3_client=s3).load()
    assert loaded.manifest.model_version == 'm6-test-1.0.0'
    assert loaded.source.startswith('s3://tumbass-models/')


def test_standalone_app_predict_batch_and_privacy(
    trained_artifact_dir: Path, caplog: pytest.LogCaptureFixture
):
    settings = SentimentSettings(
        _env_file=None,
        sentiment_service_token='secret-token',
        sentiment_model_path=str(trained_artifact_dir),
    )
    app = create_sentiment_app(settings)

    secret_comment = 'Ayam bakarnya enak banget, pelayanannya ramah dan cepat! PII-RAHASIAAA'
    with caplog.at_level(logging.INFO, logger='sentiment'), TestClient(app) as client:
        health = client.get('/health')
        assert health.status_code == 200
        assert health.json()['sentiment_ready'] is True

        # Tanpa token ditolak 401
        unauth = client.post('/v1/internal/sentiment/predict', json={'text': 'enak'})
        assert unauth.status_code == 401

        # Prediksi tunggal
        res = client.post(
            '/v1/internal/sentiment/predict',
            headers={'X-Service-Token': 'secret-token'},
            json={'text': secret_comment, 'tenantId': 't-1', 'reviewId': 'r-1'},
        )
        assert res.status_code == 200
        body = res.json()
        assert body['label'] == 'positive'
        assert body['modelVersion'] == 'm6-test-1.0.0'
        assert 0.0 <= body['probPositive'] <= 1.0

        # Prediksi batch
        batch = client.post(
            '/v1/internal/sentiment/predict-batch',
            headers={'X-Service-Token': 'secret-token'},
            json={
                'items': [
                    {'reviewId': 'r-1', 'text': 'Enak banget dan ramah'},
                    {'reviewId': 'r-2', 'text': 'Lama banget, hambar, kecewa berat'},
                ]
            },
        )
        assert batch.status_code == 200
        labels = {item['reviewId']: item['label'] for item in batch.json()['results']}
        assert labels['r-1'] == 'positive'
        assert labels['r-2'] == 'negative'

    # Privasi: teks komentar tidak boleh bocor ke log.
    assert 'PII-RAHASIAAA' not in caplog.text


def test_monolith_graceful_degradation_when_model_unavailable():
    chat_settings = Settings(
        _env_file=None,
        chat_session_public_key=PUBLIC_KEY,
        chatbot_service_token='svc-token',
        llm_provider='fake',
    )
    sentiment_settings = SentimentSettings(
        _env_file=None,
        sentiment_service_token='svc-token',
        # Tidak ada S3 maupun SENTIMENT_MODEL_PATH -> gagal load saat startup
        sentiment_model_path='',
    )
    app = create_app(
        chat_settings,
        llm=FakeLLM([Step(text='Halo!')]),
        context_provider=FakeContext(),
        sentiment_settings=sentiment_settings,
        sentiment_runtime=SentimentRuntime(sentiment_settings),
    )

    with TestClient(app) as client:
        health = client.get('/health')
        assert health.status_code == 200
        assert health.json()['status'] == 'ok'
        assert health.json()['sentiment_ready'] is False

        res = client.post(
            '/v1/internal/sentiment/predict',
            headers={'X-Service-Token': 'svc-token'},
            json={'text': 'enak banget'},
        )
        assert res.status_code == 503
        assert res.json()['detail']['kode'] == 'MODEL_UNAVAILABLE'
