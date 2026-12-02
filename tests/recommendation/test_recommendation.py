"""Mesin rekomendasi menu (rencana-rekomendasi.md 4.2): kurasi, aturan kategori,
pembelian bersama, penyaringan, keberagaman, dan endpoint internal."""

import json
import logging
import time

import pytest
from fastapi.testclient import TestClient

from app.recommendation.config import RecommendationSettings
from app.recommendation.schemas import RecommendRequest
from app.recommendation.service import recommend
from app.recommendation.standalone import create_recommendation_app

TOKEN = 'service-token-' + 'x' * 32


def item(menu_id, category, role, *, available=True, featured=False, margin=None, pop=0.0):
    return {
        'id': menu_id,
        'categoryId': category,
        'role': role,
        'available': available,
        'featured': featured,
        'marginPercentile': margin,
        'popularity': {'siang': pop},
    }


CATALOG = [
    item('gurame', 'ikan', 'utama', pop=0.9),
    item('nila', 'ikan', 'utama', pop=0.5),
    item('teh', 'minuman', 'minuman', pop=1.0),
    item('jeruk', 'minuman', 'minuman', pop=0.6),
    item('es-campur', 'minuman', 'minuman', available=False, pop=0.8),
    item('sambal', 'sambal', 'sambal', pop=0.3),
    item('lalapan', 'sayur', 'pendamping', pop=0.2),
    item('kerupuk', 'snack', 'pendamping', pop=0.4),
    item('mika', 'kemasan', 'lainnya', pop=1.0),
    item('andalan', 'hotplate', 'utama', featured=True, pop=0.1),
]


def request(**overrides) -> RecommendRequest:
    body = {
        'tenantId': 'tenant',
        'surface': 'keranjang',
        'limit': 3,
        'mealTime': 'siang',
        'catalog': CATALOG,
        **overrides,
    }
    return RecommendRequest.model_validate(body)


def ids(items):
    return [entry.menuItemId for entry in items]


def test_curated_companions_come_first_in_owner_order():
    result = recommend(
        request(cart=['gurame'], companions={'gurame': ['lalapan', 'sambal']}, limit=4)
    )
    assert ids(result)[:2] == ['lalapan', 'sambal']
    assert result[0].source == 'kurasi' and result[0].anchor == 'gurame'


def test_category_rules_complete_the_meal_and_never_offer_unavailable_or_cart_items():
    result = recommend(request(cart=['gurame'], limit=5))
    chosen = ids(result)
    # Utama ditawari minuman, sambal, pendamping; menu habis, di keranjang, dan
    # peran `lainnya` tidak pernah muncul.
    assert chosen[0] == 'teh'
    assert {'sambal'} <= set(chosen)
    assert not {'gurame', 'es-campur', 'mika'} & set(chosen)
    assert all(entry.source == 'kategori' for entry in result[:3])


def test_one_item_per_category_except_curation():
    result = recommend(request(cart=['gurame'], limit=5))
    categories = [next(i['categoryId'] for i in CATALOG if i['id'] == m) for m in ids(result)]
    assert len(categories) == len(set(categories))
    curated = recommend(request(cart=['gurame'], companions={'gurame': ['teh', 'jeruk']}, limit=3))
    assert ids(curated)[:2] == ['teh', 'jeruk']


def test_curation_may_offer_roles_that_are_never_automatic():
    result = recommend(request(cart=['gurame'], companions={'gurame': ['mika']}))
    assert ids(result)[0] == 'mika'
    assert 'mika' not in ids(recommend(request(cart=['gurame'])))


def test_co_purchase_only_when_active():
    pairs = [{'a': 'gurame', 'b': 'kerupuk', 'cooc': 40, 'lift': 3.0}]
    inactive = recommend(request(cart=['gurame'], coPurchase={'active': False, 'pairs': pairs}))
    assert all(entry.source != 'pembelian_bersama' for entry in inactive)
    active = recommend(request(cart=['gurame'], coPurchase={'active': True, 'pairs': pairs}))
    assert active[0].menuItemId == 'kerupuk'
    assert (active[0].source, active[0].anchor) == ('pembelian_bersama', 'gurame')


def test_menu_page_shows_featured_and_popular_without_unsold_items():
    result = recommend(request(surface='menu', limit=5))
    assert result[0].menuItemId == 'andalan' and result[0].source == 'andalan'
    assert all(entry.source in {'andalan', 'terlaris'} for entry in result)
    # Tanpa data penjualan, tidak ada alasan "Paling laris": hanya Andalan yang tampil.
    unsold = [dict(entry, popularity={}) for entry in CATALOG]
    assert [
        (e.menuItemId, e.source) for e in recommend(request(surface='menu', catalog=unsold))
    ] == [('andalan', 'andalan')]


def test_margin_only_breaks_ties():
    catalog = [
        item('gurame', 'ikan', 'utama'),
        item('teh', 'minuman', 'minuman', pop=0.5, margin=0.0),
        item('jeruk', 'minuman2', 'minuman', pop=0.5, margin=1.0),
        item('kopi', 'minuman3', 'minuman', pop=0.8, margin=0.0),
    ]
    result = ids(recommend(request(cart=['gurame'], catalog=catalog, limit=3)))
    # Kopi lebih laris tetap di atas walau marginnya rendah; jeruk mengalahkan teh.
    assert result == ['kopi', 'jeruk', 'teh']


def test_deterministic_and_fast_for_300_items():
    catalog = [
        item(f'm{i}', f'c{i % 20}', ['utama', 'minuman', 'pendamping'][i % 3], pop=(i % 7) / 7)
        for i in range(300)
    ]
    body = request(cart=['m0', 'm1'], catalog=catalog, limit=5)
    started = time.perf_counter()
    for _ in range(50):
        result = recommend(body)
    elapsed_ms = (time.perf_counter() - started) * 1000 / 50
    assert result == recommend(body)
    assert elapsed_ms < 20


def client(**overrides):
    settings = RecommendationSettings(_env_file=None, chatbot_service_token=TOKEN, **overrides)
    return TestClient(create_recommendation_app(settings))


def body(**overrides):
    return {
        'tenantId': 'tenant',
        'surface': 'keranjang',
        'mealTime': 'siang',
        'catalog': CATALOG,
        'cart': ['gurame'],
        **overrides,
    }


def test_endpoint_requires_service_token_and_logs_without_cart(caplog):
    with client() as http:
        assert http.post('/v1/internal/recommendation/recommend', json=body()).status_code == 401
        with caplog.at_level(logging.INFO, logger='recommendation'):
            response = http.post(
                '/v1/internal/recommendation/recommend',
                json=body(),
                headers={'X-Service-Token': TOKEN},
            )
    assert response.status_code == 200
    payload = response.json()
    assert payload['version'] == 'rec-v1'
    assert payload['items'][0]['menuItemId'] == 'teh'
    logged = json.loads(next(r.message for r in caplog.records if 'recommendation' in r.message))
    assert logged['surface'] == 'keranjang' and 'gurame' not in json.dumps(logged)


@pytest.mark.parametrize(
    ('overrides', 'status'),
    [({'recommendation_enabled': False}, 503), ({'recommendation_max_catalog': 5}, 422)],
)
def test_endpoint_disabled_or_oversized(overrides, status):
    with client(**overrides) as http:
        response = http.post(
            '/v1/internal/recommendation/recommend',
            json=body(),
            headers={'X-Service-Token': TOKEN},
        )
    assert response.status_code == status


def test_popular_items_do_not_repeat_roles_already_in_the_cart():
    # Keranjang berisi gurame + teh: minuman lain yang laris tidak ditawarkan lagi.
    result = recommend(request(cart=['gurame', 'teh'], limit=5))
    roles = {next(i['role'] for i in CATALOG if i['id'] == m) for m in ids(result)}
    assert 'minuman' not in roles and 'utama' not in roles
    assert {'sambal', 'pendamping'} & roles
