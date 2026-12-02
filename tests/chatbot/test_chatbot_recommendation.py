"""Tool rekomendasi chat memakai mesin rekomendasi lewat Nest (rencana-rekomendasi.md R3),
dengan cadangan logika terlaris saat Nest gagal."""

import json

import httpx
import pytest

from app.chatbot.auth import ChatClaims
from app.chatbot.cart import WorkingCart
from app.chatbot.nest_client import RECOMMENDATIONS_PATH, NestRecommender, UpstreamError
from app.chatbot.store import SessionState
from app.chatbot.tools import TurnState, execute_tool, prefetch_recommendations
from tests.conftest import TABLE_ID, TENANT_ID, line, menu

CLAIMS = ChatClaims(
    session_id='bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
    tenant_id=TENANT_ID,
    table_id=TABLE_ID,
    token='chat-token',
)


def state_with(catalog, recommender, lines=()):
    state = TurnState(catalog, WorkingCart(catalog, list(lines)), SessionState('s', 't', 'tbl'))
    state.recommender = recommender
    return state


async def run(state, name):
    await prefetch_recommendations(state, name)
    return json.loads(execute_tool(state, name, '{}'))


async def test_menu_recommendation_uses_engine_with_reasons(catalog):
    soto, teh = menu(catalog, 'Soto Ayam'), menu(catalog, 'Teh Melati')
    calls = []

    async def recommender(surface, cart):
        calls.append((surface, cart))
        return [
            {'menuItemId': soto.id, 'source': 'andalan', 'anchor': None},
            {'menuItemId': menu(catalog, 'Teh Tarik').id, 'source': 'terlaris', 'anchor': None},
            {'menuItemId': teh.id, 'source': 'kurasi', 'anchor': soto.id},
        ]

    result = await run(state_with(catalog, recommender), 'rekomendasi_menu')
    assert calls == [('chat', [])]
    assert result['sumber'] == 'mesin_rekomendasi'
    # Teh Tarik habis di fixture: tetap disaring walau dikirim Nest.
    assert [(m['nama'], m['alasan']) for m in result['menu']] == [
        ('Soto Ayam', 'andalan restoran'),
        ('Teh Melati', 'cocok dengan Soto Ayam'),
    ]


async def test_upsell_sends_cart_and_stays_once_per_session(catalog):
    gado = menu(catalog, 'Gado-gado')
    calls = []

    async def recommender(surface, cart):
        calls.append((surface, cart))
        return [
            {'menuItemId': menu(catalog, 'Jeruk Peras').id, 'source': 'kategori', 'anchor': None}
        ]

    state = state_with(catalog, recommender, [line(catalog, 'Gado-gado')])
    result = await run(state, 'rekomendasi_tambahan')
    assert calls == [('chat_tambahan', [gado.id])]
    assert result['kandidat'][0]['alasan'] == 'pas untuk melengkapi pesanan'
    again = await run(state, 'rekomendasi_tambahan')
    assert again['kandidat'] == [] and len(calls) == 1


async def test_failure_falls_back_to_best_sellers(catalog):
    async def broken(surface, cart):
        raise UpstreamError('Nest 503')

    result = await run(state_with(catalog, broken), 'rekomendasi_menu')
    assert result['sumber'] == 'terlaris'
    assert result['menu'][0]['nama'] == 'Nasi Goreng Spesial'


async def test_nest_recommender_sends_session_token_and_cart():
    seen = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={'data': {'items': [{'menuItemId': 'a'}]}})

    client = httpx.AsyncClient(base_url='http://nest', transport=httpx.MockTransport(handle))
    items = await NestRecommender(client, 'service-token').fetch(CLAIMS, 'chat', ['x', 'y'])
    assert items == [{'menuItemId': 'a'}]
    request = seen[0]
    assert request.url.path == RECOMMENDATIONS_PATH
    assert request.url.params['surface'] == 'chat' and request.url.params['cart'] == 'x,y'
    assert request.headers['authorization'] == 'Bearer chat-token'
    assert request.headers['x-service-token'] == 'service-token'


async def test_nest_recommender_raises_on_errors():
    client = httpx.AsyncClient(
        base_url='http://nest', transport=httpx.MockTransport(lambda _: httpx.Response(503))
    )
    with pytest.raises(UpstreamError):
        await NestRecommender(client, 'token').fetch(CLAIMS, 'chat', [])
