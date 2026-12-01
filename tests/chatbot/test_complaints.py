"""Keluhan (rencana-intent.md Fase B): tool laporkan_keluhan, batas per sesi, pengiriman ke
Nest setelah giliran, dan privasi log."""

import json
import logging
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from app.chatbot.auth import ChatClaims, verify_chat_token
from app.chatbot.cart import WorkingCart
from app.chatbot.config import Settings
from app.chatbot.llm.fake import FakeLLM, Step
from app.chatbot.nest_client import COMPLAINTS_PATH, NestComplaintSender, UpstreamError
from app.chatbot.prompts import system_prompt
from app.chatbot.store import InMemorySessionStore, SessionState
from app.chatbot.tools import (
    MAX_COMPLAINTS_PER_SESSION,
    TurnState,
    execute_tool,
    tool_definitions,
)
from app.main import create_app
from tests.conftest import PUBLIC_KEY, TABLE_ID, TENANT_ID, load_context, mint_token

CLAIMS = ChatClaims(
    session_id='bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
    tenant_id=TENANT_ID,
    table_id=TABLE_ID,
    token='chat-token',
)


def make_state(catalog, reported=0):
    session = SessionState('s', 't', 'tbl', complaints_reported=reported)
    return TurnState(catalog, WorkingCart(catalog, []), session)


def report(state, kategori='lama', ringkasan='Pesanan belum datang 30 menit'):
    arguments = json.dumps({'kategori': kategori, 'ringkasan': ringkasan})
    return json.loads(execute_tool(state, 'laporkan_keluhan', arguments))


def test_complaint_is_masked_truncated_and_counted(catalog):
    state = make_state(catalog)
    result = report(state, ringkasan='Telp saya 081234567890, ' + 'pesanan lama ' * 20)
    assert result['berhasil'] is True
    [complaint] = state.complaints
    assert complaint['category'] == 'lama'
    assert len(complaint['summary']) == 140
    assert '081234567890' not in complaint['summary'] and '081****' in complaint['summary']
    assert state.session.complaints_reported == 1


def test_one_complaint_per_turn_and_three_per_session(catalog):
    state = make_state(catalog)
    report(state)
    assert 'galat' in report(state, kategori='pelayanan')
    assert len(state.complaints) == 1

    full = make_state(catalog, reported=MAX_COMPLAINTS_PER_SESSION)
    assert 'staf' in report(full)['galat']
    assert full.complaints == []


def test_unknown_category_or_disabled_tool_is_rejected(catalog):
    assert 'galat' in report(make_state(catalog), kategori='kompensasi')
    disabled = make_state(catalog)
    disabled.complaints_enabled = False
    assert 'galat' in report(disabled)
    assert disabled.complaints == []


def test_tool_and_prompt_follow_the_switch(catalog):
    names = {d['function']['name'] for d in tool_definitions()}
    assert 'laporkan_keluhan' in names
    names = {d['function']['name'] for d in tool_definitions(complaints=False)}
    assert 'laporkan_keluhan' not in names
    assert 'laporkan_keluhan' in system_prompt(catalog)
    off = system_prompt(catalog, complaints=False)
    assert 'laporkan_keluhan' not in off and 'sarankan menyampaikannya langsung ke staf' in off


def sender(responses: list[int | Exception], calls: list):
    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        outcome = responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return httpx.Response(outcome, json={})

    client = httpx.AsyncClient(base_url='http://nest', transport=httpx.MockTransport(handle))
    return NestComplaintSender(client, 'service-token')


async def test_sender_posts_with_both_tokens_and_retries_once():
    calls: list[httpx.Request] = []
    complaints = [{'category': 'lama', 'summary': 'Pesanan belum datang'}]
    await sender([503, 201], calls).send(CLAIMS, 'msg-1', complaints)
    assert len(calls) == 2
    request = calls[0]
    assert request.url.path == COMPLAINTS_PATH
    assert request.headers['x-service-token'] == 'service-token'
    assert request.headers['authorization'] == 'Bearer chat-token'
    assert json.loads(request.content) == {'clientMessageId': 'msg-1', 'complaints': complaints}


@pytest.mark.parametrize(
    ('responses', 'attempts'),
    [([400], 1), ([500, 500], 2), ([httpx.ConnectError('x'), httpx.ConnectError('x')], 2)],
)
async def test_sender_gives_up_without_retrying_client_errors(responses, attempts):
    calls: list[httpx.Request] = []
    with pytest.raises(UpstreamError):
        await sender(responses, calls).send(CLAIMS, 'msg-1', [])
    assert len(calls) == attempts


class RecordingSender:
    def __init__(self, error: Exception | None = None):
        self.sent: list[tuple[str, str, list[dict]]] = []
        self.error = error

    async def send(self, claims, client_message_id, complaints):
        self.sent.append((claims.session_id, client_message_id, complaints))
        if self.error:
            raise self.error


def chat(sender_, steps, **overrides):
    class Context:
        async def get_context(self, claims):
            return load_context()

    settings = Settings(
        _env_file=None,
        chat_session_public_key=PUBLIC_KEY,
        llm_provider='fake',
        intent_enabled=False,
        **overrides,
    )
    store = InMemorySessionStore()
    app = create_app(
        settings,
        llm=FakeLLM(steps),
        context_provider=Context(),
        store=store,
        complaint_sender=sender_,
    )
    return TestClient(app), store


COMPLAINT_STEPS = [
    Step(
        tool_calls=[
            ('laporkan_keluhan', {'kategori': 'lama', 'ringkasan': 'Pesanan RAHASIA belum datang'})
        ]
    ),
    Step(text='Maaf ya, sudah aku teruskan ke staf.'),
]


def send_message(client, token, message='kok lama banget'):
    return client.post(
        '/v1/chat/messages',
        headers={'Authorization': f'Bearer {token}'},
        json={'message': message, 'cart': [], 'clientMessageId': str(uuid.uuid4())},
    )


def test_complaint_is_sent_after_turn_without_summary_in_logs(caplog):
    recorder = RecordingSender()
    client, store = chat(recorder, list(COMPLAINT_STEPS), complaints_enabled=True)
    token = mint_token()
    with caplog.at_level(logging.INFO, logger='chatbot'), client:
        response = send_message(client, token)
        client.portal.call(client.app.state.chatbot_runtime.drain_background)

    assert 'event: selesai' in response.text
    [(_, _, complaints)] = recorder.sent
    assert complaints == [{'category': 'lama', 'summary': 'Pesanan RAHASIA belum datang'}]
    assert 'complaint_sent' in caplog.text and 'RAHASIA' not in caplog.text
    claims = verify_chat_token(token, PUBLIC_KEY)
    assert store._get(claims).complaints_reported == 1


def test_failed_delivery_does_not_change_the_reply(caplog):
    client, _ = chat(
        RecordingSender(UpstreamError('Nest 503')), list(COMPLAINT_STEPS), complaints_enabled=True
    )
    with caplog.at_level(logging.INFO, logger='chatbot'), client:
        response = send_message(client, mint_token())
        client.portal.call(client.app.state.chatbot_runtime.drain_background)
    assert '"delta": "teruskan "' in response.text and 'event: selesai' in response.text
    assert 'complaint_send_failed' in caplog.text


def test_disabled_switch_sends_nothing():
    recorder = RecordingSender()
    client, _ = chat(recorder, list(COMPLAINT_STEPS))
    with client:
        response = send_message(client, mint_token())
        client.portal.call(client.app.state.chatbot_runtime.drain_background)
    assert response.status_code == 200
    assert recorder.sent == []
