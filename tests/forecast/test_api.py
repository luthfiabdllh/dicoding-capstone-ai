"""Endpoint internal forecast: autentikasi, validasi, ketersediaan model, dan pemuat artefak."""

from __future__ import annotations

import json

import joblib
import pytest
from fastapi.testclient import TestClient

from app.forecast.config import ForecastSettings
from app.forecast.loader import ArtifactError, ArtifactLoader, verify_and_load_local
from app.forecast.standalone import create_forecast_app
from tests.forecast.conftest import (
    TOKEN,
    make_manifest,
    make_request,
    synthetic_usage,
    train_tiny_model,
)

HEADERS = {'X-Service-Token': TOKEN}
PREDICT = '/v1/internal/forecast/predict'
ADVICE = '/v1/internal/forecast/stock-advice'
RELOAD = '/v1/internal/forecast/reload'


@pytest.fixture
def client(settings, tiny_model):
    with TestClient(create_forecast_app(settings, initial_model=tiny_model)) as test_client:
        yield test_client


def test_health_reports_model(client):
    body = client.get('/health').json()
    assert body['forecast_ready'] is True
    assert body['forecast_model_version'] == 'forecast-test'


@pytest.mark.parametrize('path', [PREDICT, ADVICE, RELOAD])
def test_service_token_is_required(client, path):
    assert client.post(path, json=make_request()).status_code == 401
    wrong = {'X-Service-Token': 'salah'}
    response = client.post(path, json=make_request(), headers=wrong)
    assert response.status_code == 401
    assert response.json()['detail']['kode'] == 'UNAUTHORIZED'


def test_predict_returns_forecast(client):
    response = client.post(PREDICT, json=make_request(), headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body['modelVersion'] == 'forecast-test'
    assert body['dates'][0] == '2026-11-01' and len(body['dates']) == 7
    assert len(body['items']) == 12
    assert body['items'][11]['daily'] is None  # tanpa riwayat


def test_stock_advice_requires_current_stock(client):
    body = make_request()
    body['ingredients'][3]['currentStock'] = None
    response = client.post(ADVICE, json=body, headers=HEADERS)
    assert response.status_code == 422
    assert response.json()['detail']['kode'] == 'INVALID_REQUEST'


def test_stock_advice_returns_purchases(client):
    response = client.post(ADVICE, json=make_request(), headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body['totalEstimatedCostIdr'] == sum(i['estimatedCostIdr'] for i in body['items'])
    assert all(item['suggestedPurchase'] >= 0 for item in body['items'])


def test_invalid_payload_is_rejected(client):
    body = make_request()
    body['ingredients'][0]['usage'] = body['ingredients'][0]['usage'][:10]
    assert client.post(PREDICT, json=body, headers=HEADERS).status_code == 422


def test_too_many_ingredients_is_rejected(tiny_model):
    small = ForecastSettings(
        _env_file=None, forecast_service_token=TOKEN, forecast_max_ingredients=3
    )
    with TestClient(create_forecast_app(small, initial_model=tiny_model)) as test_client:
        response = test_client.post(PREDICT, json=make_request(), headers=HEADERS)
    assert response.status_code == 422
    assert 'Maksimal 3 bahan' in response.json()['detail']['pesan']


def test_history_longer_than_limit_is_rejected(tiny_model):
    short = ForecastSettings(
        _env_file=None, forecast_service_token=TOKEN, forecast_max_history_days=50
    )
    with TestClient(create_forecast_app(short, initial_model=tiny_model)) as test_client:
        response = test_client.post(PREDICT, json=make_request(), headers=HEADERS)
    assert response.status_code == 422


def test_model_unavailable_degrades_gracefully(settings):
    # Tanpa sumber model: startup tidak gagal, endpoint menjawab 503 yang jelas.
    with TestClient(create_forecast_app(settings)) as test_client:
        assert test_client.get('/health').json()['forecast_ready'] is False
        response = test_client.post(PREDICT, json=make_request(), headers=HEADERS)
        assert response.status_code == 503
        assert response.json()['detail']['kode'] == 'MODEL_UNAVAILABLE'
        reload = test_client.post(RELOAD, headers=HEADERS)
        assert reload.status_code == 503


def test_disabled_module_returns_503(tiny_model):
    off = ForecastSettings(_env_file=None, forecast_service_token=TOKEN, forecast_enabled=False)
    with TestClient(create_forecast_app(off, initial_model=tiny_model)) as test_client:
        assert test_client.post(PREDICT, json=make_request(), headers=HEADERS).status_code == 503


def _write_artifact(directory, *, sha_override=None, schema='forecast-v1'):
    model, columns = train_tiny_model(synthetic_usage())
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / 'model.joblib')
    from app.core.artifacts import sha256_file

    manifest = make_manifest(
        columns,
        sha256=sha_override or sha256_file(directory / 'model.joblib'),
        feature_schema_version=schema,
    )
    (directory / 'manifest.json').write_text(manifest.model_dump_json(), encoding='utf-8')
    return directory


def test_local_artifact_loads_and_serves(tmp_path):
    artifact = _write_artifact(tmp_path / 'forecast-test')
    settings = ForecastSettings(
        _env_file=None, forecast_service_token=TOKEN, forecast_model_path=str(artifact)
    )
    with TestClient(create_forecast_app(settings)) as test_client:
        assert test_client.get('/health').json()['forecast_ready'] is True
        assert test_client.post(PREDICT, json=make_request(), headers=HEADERS).status_code == 200
        reloaded = test_client.post(RELOAD, headers=HEADERS)
        assert reloaded.status_code == 200 and reloaded.json()['status'] == 'reloaded'


def test_artifact_with_wrong_checksum_is_rejected(tmp_path):
    artifact = _write_artifact(tmp_path / 'bad', sha_override='0' * 64)
    with pytest.raises(ArtifactError, match='SHA-256'):
        verify_and_load_local(artifact / 'manifest.json', artifact / 'model.joblib', source='test')


def test_artifact_with_other_feature_schema_is_rejected(tmp_path):
    artifact = _write_artifact(tmp_path / 'old', schema='forecast-v0')
    with pytest.raises(ArtifactError, match='skema fitur'):
        verify_and_load_local(artifact / 'manifest.json', artifact / 'model.joblib', source='test')


def test_loader_without_source_raises(settings):
    with pytest.raises(ArtifactError, match='belum dikonfigurasi'):
        ArtifactLoader(settings).load()


def test_manifest_roundtrip_has_required_fields(tmp_path):
    artifact = _write_artifact(tmp_path / 'ok')
    data = json.loads((artifact / 'manifest.json').read_text(encoding='utf-8'))
    for key in ('model_version', 'sha256', 'columns', 'safety_quantiles', 'service_level'):
        assert key in data
