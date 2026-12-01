"""Pelabelan intent setelah giliran (rencana-intent.md Fase A): aturan, model, cadangan LLM,
pemuat artefak, tugas latar di router, penyimpanan, dan agregat metrik."""

import io
import json
import logging
import os
import random
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.chatbot.auth import verify_chat_token
from app.chatbot.config import Settings
from app.chatbot.intent import INTENT_VERSION, LABELS, IntentResult
from app.chatbot.intent_dataset import generate
from app.chatbot.intent_features import FEATURE_SCHEMA_VERSION, build_intent_pipeline
from app.chatbot.intent_service import IntentLabeler, load_intent_model
from app.chatbot.llm.base import LLMError
from app.chatbot.llm.fake import FakeLLM, Step
from app.chatbot.store import InMemorySessionStore, IntentReview, TurnRecord
from app.core.artifacts import ArtifactError, sha256_file
from app.main import create_app
from tests.conftest import PUBLIC_KEY, TENANT_ID, load_context, mint_token

MENU_PATH = Path(__file__).parents[2] / 'data' / 'intent' / 'menu_banyu_bening.json'
DATABASE_URL = os.environ.get('TEST_DATABASE_URL', '')
needs_postgres = pytest.mark.skipif(not DATABASE_URL, reason='TEST_DATABASE_URL tidak diisi')
SERVICE_TOKEN = 'service-token-' + 'x' * 32
MENU = ('Soto Ayam', 'Es Teh Manis')


def settings(**overrides) -> Settings:
    return Settings(
        _env_file=None,
        chat_session_public_key=PUBLIC_KEY,
        llm_provider='fake',
        chatbot_service_token=SERVICE_TOKEN,
        **overrides,
    )


def write_artifact(directory: Path, model, **manifest_overrides) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / 'model.joblib')
    manifest = {
        'model_version': 'intent-test-1',
        'intent_version': INTENT_VERSION,
        'feature_schema_version': FEATURE_SCHEMA_VERSION,
        'sklearn_version': '0.0.0',
        'model_key': 'intent/models/intent-test-1/model.joblib',
        'sha256': sha256_file(directory / 'model.joblib'),
        'labels': sorted(LABELS),
        'threshold': 0.7,
        **manifest_overrides,
    }
    (directory / 'manifest.json').write_text(json.dumps(manifest))
    return directory


@pytest.fixture(scope='module')
def trained_model():
    menu = json.loads(MENU_PATH.read_text(encoding='utf-8'))
    examples = generate(menu, per_label=60, seed=3)
    model = build_intent_pipeline(c=4.0)
    model.fit([(e.sebelumnya, e.pesan) for e in examples], [e.label for e in examples])
    return model


@pytest.fixture
def artifact_dir(tmp_path, trained_model) -> Path:
    return write_artifact(tmp_path / 'intent', trained_model)


class FailingLLM(FakeLLM):
    async def complete_json(self, messages, max_tokens):
        raise LLMError('fake: 503')


async def labeler(artifact_dir=None, llm=None, **overrides) -> IntentLabeler:
    config = settings(
        intent_model_path=str(artifact_dir or ''),
        llm_price_input_per_mtok=1.0,
        llm_price_output_per_mtok=2.0,
        intent_review_sample_rate=0.0,
        **overrides,
    )
    result = IntentLabeler(config, llm, rng=random.Random(0))
    await result.startup()
    return result


async def test_tool_rule_wins_without_calling_model_or_llm(artifact_dir):
    llm = FakeLLM([], json_reply='{"intent": "keluhan"}')
    result = await (await labeler(artifact_dir, llm)).label(
        ['cari_menu', 'tambah_ke_keranjang'], '', 'soto 2 sama menu apa aja', MENU
    )
    assert (result.intent, result.source, result.confidence) == ('pemesanan', 'aturan', 1.0)
    assert result.review_reason is None
    assert llm.calls == []


async def test_confident_model_labels_without_llm(artifact_dir):
    llm = FakeLLM([], json_reply='{"intent": "keluhan"}')
    service = await labeler(artifact_dir, llm, intent_threshold=0.01)
    result = await service.label([], 'Ada yang bisa dibantu?', 'halo kak', MENU)
    assert result.source == 'model'
    assert result.intent in LABELS
    assert result.model_version == 'intent-test-1'
    assert llm.calls == []


async def test_unsure_model_falls_back_to_llm_and_is_queued(artifact_dir):
    llm = FakeLLM([], json_reply='{"intent": "keluhan"}')
    service = await labeler(artifact_dir, llm, intent_threshold=1.0)
    result = await service.label([], '', 'kok lama banget ya', MENU)
    assert (result.intent, result.source, result.llm_intent) == ('keluhan', 'llm', 'keluhan')
    assert result.model_intent in LABELS and result.model_confidence is not None
    assert (result.tokens_in, result.tokens_out) == (100, 20)
    assert result.cost_usd == pytest.approx((100 * 1.0 + 20 * 2.0) / 1_000_000)
    assert result.review_reason == 'sulit'
    # Pesan pelanggan dikirim sebagai data di pesan pengguna, bukan di instruksi sistem.
    assert 'kok lama banget ya' in llm.calls[0][1]['content']


@pytest.mark.parametrize('llm', [FakeLLM([], json_reply='{"intent": "salam"}'), FailingLLM([])])
async def test_invalid_or_failed_llm_keeps_unsure_model_label(artifact_dir, llm):
    service = await labeler(artifact_dir, llm, intent_threshold=1.0)
    result = await service.label([], '', 'mboten', MENU)
    assert result.source == 'model'
    assert result.llm_intent is None
    assert result.review_reason == 'sulit'


async def test_without_model_uses_llm_or_returns_nothing():
    service = await labeler(None, FakeLLM([], json_reply='{"intent": "info_resto"}'))
    assert service.health()['model_ready'] is False
    result = await service.label([], '', 'wifinya apa?', MENU)
    assert (result.intent, result.source, result.model_intent) == ('info_resto', 'llm', None)

    service = await labeler(None, FakeLLM([], json_reply='nope'))
    assert await service.label([], '', 'wifinya apa?', MENU) is None


async def test_random_sample_is_queued_even_for_rules(artifact_dir):
    service = await labeler(artifact_dir, FakeLLM([]))
    service.settings.intent_review_sample_rate = 1.0
    result = await service.label(['info_tenant'], '', 'jam buka?', MENU)
    assert result.review_reason == 'acak'


@pytest.mark.parametrize(
    ('overrides', 'error'),
    [
        ({'sha256': '0' * 64}, 'SHA-256'),
        ({'intent_version': 'v0'}, 'Versi label'),
        ({'feature_schema_version': '0'}, 'skema fitur'),
        ({'labels': ['pemesanan', 'lainnya']}, 'Label model'),
    ],
)
def test_loader_rejects_mismatched_artifacts(tmp_path, trained_model, overrides, error):
    directory = write_artifact(tmp_path / 'bad', trained_model, **overrides)
    with pytest.raises(ArtifactError, match=error):
        load_intent_model(settings(intent_model_path=str(directory)))


def test_loader_downloads_from_s3_and_warns_on_sklearn_version(tmp_path, artifact_dir):
    class FakeS3:
        objects = {
            'intent/models/latest.json': json.dumps(
                {'manifestKey': 'intent/models/intent-test-1/manifest.json'}
            ).encode(),
            'intent/models/intent-test-1/manifest.json': (
                artifact_dir / 'manifest.json'
            ).read_bytes(),
            'intent/models/intent-test-1/model.joblib': (
                artifact_dir / 'model.joblib'
            ).read_bytes(),
        }

        def get_object(self, *, Bucket, Key):  # noqa: N803
            return {'Body': io.BytesIO(self.objects[Key])}

    config = settings(
        sentiment_s3_bucket='models',  # kredensial sentimen dipakai bila INTENT_S3_* kosong
        sentiment_s3_access_key='key',
        sentiment_s3_secret_key='secret',
        intent_cache_dir=str(tmp_path / 'cache'),
    )
    loaded = load_intent_model(config, s3_client=FakeS3())
    assert loaded.source == 's3://models/intent/models/intent-test-1/model.joblib'
    assert 'scikit-learn artefak 0.0.0' in loaded.warning


def chat_client(llm, store, **overrides):
    context = load_context()

    class Context:
        async def get_context(self, claims):
            return context

    app = create_app(settings(**overrides), llm=llm, context_provider=Context(), store=store)
    return TestClient(app)


def send(client, token, message, client_message_id):
    return client.post(
        '/v1/chat/messages',
        headers={'Authorization': f'Bearer {token}'},
        json={'message': message, 'cart': [], 'clientMessageId': client_message_id},
    )


def test_turn_is_labeled_in_background_with_previous_reply(caplog):
    store = InMemorySessionStore()
    llm = FakeLLM(
        [Step(text='Halo! Mau pesan apa?'), Step(text='Sudah aku teruskan ke staf.')],
        json_reply='{"intent": "keluhan"}',
    )
    token = mint_token(session_id='17e70000-0000-4000-8000-000000000001')
    claims = verify_chat_token(token, PUBLIC_KEY)
    first, second = str(uuid.uuid4()), str(uuid.uuid4())
    with (
        caplog.at_level(logging.INFO, logger='chatbot'),
        chat_client(llm, store, intent_review_sample_rate=0.0) as client,
    ):
        send(client, token, 'halo', first)
        reply = send(client, token, 'kok lama banget, nomorku 081234567890', second)
        client.portal.call(client.app.state.chatbot_runtime.drain_background)

    assert reply.status_code == 200
    turns = store._get(claims).turns
    assert turns[second].intent.intent == 'keluhan'
    assert turns[second].intent.source == 'llm'
    # Prompt pelabel memuat balasan asisten sebelumnya.
    assert 'ASISTEN SEBELUMNYA: Halo! Mau pesan apa?' in llm.calls[-1][1]['content']
    queued = [review for tenant, _, review, _ in store.reviews if tenant == TENANT_ID]
    assert queued[-1].reason == 'sulit'
    assert '081****' in queued[-1].message and '081234567890' not in queued[-1].message
    logged = [json.loads(r.message) for r in caplog.records if 'chat_intent' in r.message]
    assert logged[-1]['intent'] == 'keluhan'
    assert 'lama banget' not in caplog.text


def test_labeling_failure_does_not_affect_the_turn(caplog):
    class BrokenStore(InMemorySessionStore):
        async def set_intent(self, *args, **kwargs):
            raise RuntimeError('db mati')

    store = BrokenStore()
    llm = FakeLLM([Step(text='Siap.')], json_reply='{"intent": "sapaan_penutup"}')
    token = mint_token()
    with caplog.at_level(logging.INFO, logger='chatbot'), chat_client(llm, store) as client:
        response = send(client, token, 'halo', str(uuid.uuid4()))
        client.portal.call(client.app.state.chatbot_runtime.drain_background)
    assert response.status_code == 200
    assert '"event": "selesai"' in response.text or 'event: selesai' in response.text
    assert 'chat_intent_failed' in caplog.text


def test_intent_disabled_skips_labeling():
    store = InMemorySessionStore()
    llm = FakeLLM([Step(text='Siap.')], json_reply='{"intent": "sapaan_penutup"}')
    token = mint_token()
    with chat_client(llm, store, intent_enabled=False) as client:
        send(client, token, 'halo', str(uuid.uuid4()))
        client.portal.call(client.app.state.chatbot_runtime.drain_background)
    assert len(llm.calls) == 1


def test_reload_endpoint_requires_service_token_and_reports_version(artifact_dir):
    with chat_client(FakeLLM([]), InMemorySessionStore()) as client:
        assert client.post('/v1/intent/reload').status_code == 404
        assert client.post('/v1/internal/intent/reload').status_code == 401
        missing = client.post(
            '/v1/internal/intent/reload', headers={'X-Service-Token': SERVICE_TOKEN}
        )
        assert missing.status_code == 503
        assert client.get('/health').json()['intent']['model_ready'] is False
    with chat_client(
        FakeLLM([]), InMemorySessionStore(), intent_model_path=str(artifact_dir)
    ) as client:
        reloaded = client.post(
            '/v1/internal/intent/reload', headers={'X-Service-Token': SERVICE_TOKEN}
        )
        assert reloaded.json()['modelVersion'] == 'intent-test-1'
        assert client.get('/health').json()['intent']['model_version'] == 'intent-test-1'


@pytest.fixture
async def pg_store():
    from app.chatbot.db import PostgresSessionStore, create_engine

    engine = create_engine(DATABASE_URL)
    async with engine.begin() as connection:
        await connection.execute(
            text('TRUNCATE chatbot.messages, chatbot.sessions, chatbot.intent_review_queue')
        )
    yield PostgresSessionStore(engine)
    await engine.dispose()


@needs_postgres
async def test_postgres_stores_intent_queue_limit_and_metrics(pg_store):
    from app.chatbot.metrics import MetricsRequest, collect_metrics

    claims = verify_chat_token(mint_token(), PUBLIC_KEY)
    session = await pg_store.load(claims, 10)
    ids = [str(uuid.uuid4()) for _ in range(3)]
    for client_message_id in ids:
        assert await pg_store.begin_turn(claims, client_message_id, 'halo')
        await pg_store.finish_turn(claims, TurnRecord(client_message_id, 'failed', [], session))
    hard = IntentResult(
        'keluhan', 'llm', None, 'intent-test-1', 'pemesanan', 0.41, 'keluhan', 120, 8, 0.0001
    )
    review = IntentReview('Mau pesan apa?', 'telp 081234567890 lama', 'sulit', daily_limit=1)
    await pg_store.set_intent(claims, ids[0], hard, review)
    # Batas harian per tenant: contoh kedua tidak masuk antrean, label tetap tersimpan.
    await pg_store.set_intent(claims, ids[1], hard, review)
    await pg_store.set_intent(
        claims,
        ids[2],
        IntentResult(
            'pemesanan',
            'model',
            0.95,
            secondary=('info_resto', 'tanya_menu'),
            topic='wifi',
            unanswered=True,
        ),
    )

    async with pg_store.engine.connect() as connection:
        queue = (await connection.execute(text('SELECT * FROM chatbot.intent_review_queue'))).all()
        stored = (
            await connection.execute(
                text(
                    'SELECT intent, intent_source, intent_version FROM chatbot.messages '
                    "WHERE role = 'user' ORDER BY id"
                )
            )
        ).all()
    assert len(queue) == 1
    assert queue[0].message == 'telp 081**** lama'
    assert (queue[0].model_intent, queue[0].llm_intent) == ('pemesanan', 'keluhan')
    assert [tuple(row) for row in stored] == [
        ('keluhan', 'llm', INTENT_VERSION),
        ('keluhan', 'llm', INTENT_VERSION),
        ('pemesanan', 'model', INTENT_VERSION),
    ]

    now = datetime.now(UTC)
    request = MetricsRequest.model_validate(
        {
            'from': (now - timedelta(hours=1)).isoformat(),
            'to': (now + timedelta(hours=1)).isoformat(),
            'tenants': [{'id': TENANT_ID, 'timezone': 'Asia/Jakarta'}],
            'includeSessions': True,
        }
    )
    intents = (await collect_metrics(pg_store.engine, request))['tenants'][0]['intents']
    # Label kedua ikut dihitung; topik info dan pertanyaan tak terjawab per topik.
    assert intents['byIntentAny']['info_resto'] == 1
    assert intents['byIntentAny']['pemesanan'] == 1
    assert intents['byIntentAny']['keluhan'] == 2
    assert intents['infoTopics']['wifi'] == 1
    assert intents['unanswered'] == {'total': 1, 'byKey': {'wifi': 1}}
    assert intents['menuQuestionSessions'] == {
        'count': 1,
        'truncated': False,
        'sessionIds': [claims.session_id],
    }
    assert intents['byIntent']['keluhan'] == 2
    assert intents['byIntent']['pemesanan'] == 1
    assert intents['byIntent']['belum_berlabel'] == 0
    assert intents['health']['bySource'] == {'aturan': 0, 'model': 1, 'llm': 2}
    assert intents['health']['modelConfidence'][9] == 1
    assert (intents['health']['llmChecked'], intents['health']['modelLlmDisagreed']) == (1, 1)
    assert intents['health']['tokensIn'] == 240

    assert await pg_store.purge_reviews(90) == 0


@pytest.mark.parametrize('beta', [True, False])
def test_metrics_endpoint_reports_beta_flag_from_settings(monkeypatch, beta):
    import app.chatbot.router as router_module

    async def fake_collect(engine, request):
        intents = {'version': 'v1', 'byIntent': {}, 'byDay': [], 'health': {}}
        return {'tenants': [{'tenantId': TENANT_ID, 'intents': dict(intents)}], 'combined': None}

    class EngineStore(InMemorySessionStore):
        engine = object()

    monkeypatch.setattr(router_module, 'collect_metrics', fake_collect)
    with chat_client(FakeLLM([]), EngineStore(), intent_beta=beta) as client:
        response = client.post(
            '/v1/internal/metrics',
            headers={'X-Service-Token': SERVICE_TOKEN},
            json={
                'from': '2026-11-22T17:00:00Z',
                'to': '2026-11-23T17:00:00Z',
                'tenants': [{'id': TENANT_ID, 'timezone': 'Asia/Jakarta'}],
            },
        )
    assert response.json()['tenants'][0]['intents']['beta'] is beta
