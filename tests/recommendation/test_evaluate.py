"""Evaluasi offline rekomendasi (scripts/evaluate_recommendation.py) pada data kecil buatan."""

import csv
from datetime import UTC, datetime, timedelta

from app.recommendation.schemas import RecommendRequest
from app.recommendation.service import recommend
from scripts.evaluate_recommendation import evaluate, load_orders, report_markdown

START = datetime(2027, 1, 1, 12, tzinfo=UTC)
MENUS = {
    'gurame': ('ikan', 'utama'),
    'nila': ('ikan', 'utama'),
    'teh': ('minuman', 'minuman'),
    'jeruk': ('minuman', 'minuman'),
    'kerupuk': ('snack', 'pendamping'),
}


def write_orders(path, baskets):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['order_id', 'created_at', 'menu_item_id', 'category_id', 'role'])
        for index, (day, items) in enumerate(baskets):
            for menu_id in items:
                category, role = MENUS[menu_id]
                created = (START + timedelta(days=day)).isoformat()
                writer.writerow([f'o{index}', created, menu_id, category, role])


def test_chronological_split_and_variants(tmp_path):
    # Latih: gurame selalu dengan kerupuk; jeruk lebih laris dari teh secara umum.
    baskets = [(0, ['gurame', 'kerupuk'])] * 8 + [(1, ['jeruk'])] * 10 + [(1, ['nila', 'teh'])] * 2
    # Uji: gurame + kerupuk lagi (sesudah batas).
    baskets += [(10, ['gurame', 'kerupuk'])] * 4
    path = tmp_path / 'pesanan.csv'
    write_orders(path, baskets)
    orders, menus = load_orders(path)
    result = evaluate(orders, menus, START + timedelta(days=5))

    assert result['pesanan_latih'] == 20
    assert result['pesanan_uji_multi_menu'] == 4
    assert result['pasangan_pembelian_bersama'] == 1
    rows = result['hasil']
    # Pembelian bersama menemukan kerupuk dari gurame (dan sebaliknya) di posisi pertama.
    assert rows['pembelian_bersama']['hit_rate@3'] == 1.0
    assert rows['gabungan']['hit_rate@3'] == 1.0
    assert rows['pembelian_bersama']['uji'] == 8
    assert '| gabungan |' in report_markdown(result, START)


def test_rules_switch_only_affects_offline_requests():
    catalog = [
        {'id': m, 'categoryId': c, 'role': r, 'available': True, 'popularity': {'siang': 0.5}}
        for m, (c, r) in MENUS.items()
    ]
    body = {
        'tenantId': 't',
        'surface': 'keranjang',
        'mealTime': 'siang',
        'cart': ['gurame'],
        'catalog': catalog,
        'limit': 5,
    }
    with_rules = recommend(RecommendRequest.model_validate(body))
    without = recommend(RecommendRequest.model_validate({**body, 'useCategoryRules': False}))
    assert {item.source for item in with_rules} == {'kategori'}
    assert {item.source for item in without} == {'terlaris'}
