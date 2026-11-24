import json

import httpx
import pytest

from app.chatbot.auth import ChatAuthError, ChatClaims
from app.chatbot.nest_client import CONTEXT_PATH, NestContextProvider, UpstreamError
from tests.conftest import FIXTURE, TABLE_ID, TENANT_ID

CLAIMS = ChatClaims(
    session_id='bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
    tenant_id=TENANT_ID,
    table_id=TABLE_ID,
    token='chat-token',
)


def provider(status: int, body: dict, calls: list | None = None) -> NestContextProvider:
    def handle(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(request)
        return httpx.Response(status, json=body)

    client = httpx.AsyncClient(base_url='http://nest', transport=httpx.MockTransport(handle))
    return NestContextProvider(client, 'service-token')


def nest_error(code: str) -> dict:
    # Envelope galat Nest: { error: { code, message } }.
    return {'error': {'code': code, 'message': '...'}}


async def test_sends_service_token_and_session_token():
    calls: list[httpx.Request] = []
    context = await provider(200, {'data': json.loads(FIXTURE.read_text())}, calls).get_context(
        CLAIMS
    )
    assert context.tenant.name
    assert calls[0].url.path == CONTEXT_PATH
    assert calls[0].headers['x-service-token'] == 'service-token'
    assert calls[0].headers['authorization'] == 'Bearer chat-token'


@pytest.mark.parametrize(
    'nest_code, code',
    [
        ('CHAT_SESSION_EXPIRED', 'TOKEN_EXPIRED'),
        ('CHAT_SESSION_REVOKED', 'TOKEN_INVALID'),
        ('CHAT_SESSION_INVALID', 'TOKEN_INVALID'),
    ],
)
async def test_maps_session_errors(nest_code, code):
    with pytest.raises(ChatAuthError) as raised:
        await provider(401, nest_error(nest_code)).get_context(CLAIMS)
    assert raised.value.code == code


async def test_wrong_service_token_is_not_blamed_on_the_session():
    # Frontend membuang sesi pada TOKEN_INVALID; salah konfigurasi harus jadi galat layanan.
    with pytest.raises(UpstreamError):
        await provider(401, nest_error('CHATBOT_SERVICE_UNAUTHORIZED')).get_context(CLAIMS)


async def test_context_outside_the_contract_is_an_upstream_error():
    with pytest.raises(UpstreamError):
        await provider(200, {'data': {'tenant': {}}}).get_context(CLAIMS)
