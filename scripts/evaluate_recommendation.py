"""Evaluasi offline mesin rekomendasi pada pesanan nyata (rencana-rekomendasi.md Fase R5).

Menggantikan angka Kode B (yang dihitung dari keranjang sintetis). Pembagian kronologis:
pesanan sebelum `--batas` dipakai untuk popularitas dan pasangan pembelian bersama,
pesanan sesudahnya diuji. Tiap pesanan uji berisi >= 2 menu diuji leave-one-out: satu
menu disembunyikan, sisanya menjadi keranjang, lalu dicek apakah menu itu muncul di
top-k rekomendasi tempat `keranjang`.

Ekspor data (role database yang bisa membaca skema Nest, hanya-baca):

    psql "$NEST_DATABASE_URL" -c "\\copy (
      SELECT o.id AS order_id, o.created_at, i.menu_item_id, c.id AS category_id,
             coalesce(r.role::text, 'utama') AS role
      FROM orders o
      JOIN order_items i ON i.order_id = o.id AND i.tenant_id = o.tenant_id
      JOIN menu_items m ON m.id = i.menu_item_id AND m.tenant_id = i.tenant_id
      JOIN categories c ON c.id = m.category_id AND c.tenant_id = m.tenant_id
      LEFT JOIN recommendation_category_roles r
        ON r.tenant_id = c.tenant_id AND r.category_id = c.id
      WHERE o.tenant_id = '<tenant>'
        AND o.status IN ('paid', 'processing', 'ready', 'delivered')
    ) TO 'pesanan.csv' CSV HEADER"

    .venv/bin/python scripts/evaluate_recommendation.py pesanan.csv --batas 2027-02-01

File CSV berisi data pesanan tenant; simpan di luar repo.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.recommendation.schemas import RecommendRequest  # noqa: E402
from app.recommendation.service import recommend  # noqa: E402

# Sama dengan Nest (recommendation-signals.service.ts).
CO_PURCHASE_MIN_PAIR = 5
VARIANTS = {
    'terlaris': {'rules': False, 'co_purchase': False},
    'aturan_kategori': {'rules': True, 'co_purchase': False},
    'pembelian_bersama': {'rules': False, 'co_purchase': True},
    'gabungan': {'rules': True, 'co_purchase': True},
}


def load_orders(path: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    """Pesanan (waktu + set menu) dan katalog (kategori + peran) dari CSV ekspor."""
    orders: dict[str, dict] = {}
    menus: dict[str, dict] = {}
    with path.open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            created = datetime.fromisoformat(row['created_at'].replace('Z', '+00:00'))
            order = orders.setdefault(row['order_id'], {'at': created, 'items': set()})
            order['items'].add(row['menu_item_id'])
            menus[row['menu_item_id']] = {
                'categoryId': row['category_id'],
                'role': row['role'],
            }
    return orders, menus


def train_signals(train: list[dict]) -> tuple[Counter, list[dict]]:
    """Popularitas (jumlah pesanan) dan pasangan pembelian bersama dari pesanan latih."""
    popularity: Counter = Counter()
    pair_counts: Counter = Counter()
    multi = [order['items'] for order in train if len(order['items']) >= 2]
    for order in train:
        popularity.update(order['items'])
    item_counts: Counter = Counter()
    for items in multi:
        item_counts.update(items)
        pair_counts.update(combinations(sorted(items), 2))
    pairs = [
        {
            'a': a,
            'b': b,
            'cooc': count,
            'lift': count * len(multi) / (item_counts[a] * item_counts[b]),
        }
        for (a, b), count in pair_counts.items()
        if count >= CO_PURCHASE_MIN_PAIR
    ]
    return popularity, pairs


def evaluate(orders: dict[str, dict], menus: dict[str, dict], cutoff: datetime, ks=(3, 5)):
    train = [order for order in orders.values() if order['at'] < cutoff]
    test = [
        order for order in orders.values() if order['at'] >= cutoff and len(order['items']) >= 2
    ]
    popularity, pairs = train_signals(train)
    top = max(popularity.values(), default=1)
    results = {}
    for name, variant in VARIANTS.items():
        catalog = [
            {
                'id': menu_id,
                'categoryId': menu['categoryId'],
                'role': menu['role'],
                'available': True,
                'popularity': {'siang': popularity[menu_id] / top},
            }
            for menu_id, menu in menus.items()
        ]
        hits = Counter()
        recommended: set[str] = set()
        trials = 0
        for order in test:
            for hidden in order['items']:
                cart = sorted(order['items'] - {hidden})
                request = RecommendRequest.model_validate(
                    {
                        'tenantId': 'eval',
                        'surface': 'keranjang',
                        'limit': max(ks),
                        'mealTime': 'siang',
                        'cart': cart,
                        'catalog': catalog,
                        'useCategoryRules': variant['rules'],
                        'coPurchase': {
                            'active': variant['co_purchase'],
                            'pairs': pairs if variant['co_purchase'] else [],
                        },
                    }
                )
                ranked = [item.menuItemId for item in recommend(request)]
                recommended.update(ranked)
                trials += 1
                for k in ks:
                    hits[k] += hidden in ranked[:k]
        results[name] = {
            'uji': trials,
            **{f'hit_rate@{k}': round(hits[k] / trials, 4) if trials else None for k in ks},
            'cakupan_katalog': round(len(recommended) / len(menus), 4) if menus else None,
        }
    return {
        'pesanan_latih': len(train),
        'pesanan_latih_multi_menu': sum(len(order['items']) >= 2 for order in train),
        'pesanan_uji_multi_menu': len(test),
        'pasangan_pembelian_bersama': len(pairs),
        'hasil': results,
    }


def report_markdown(result: dict, cutoff: datetime) -> str:
    lines = [
        '# Evaluasi offline rekomendasi (data nyata)',
        '',
        f'- Batas kronologis: {cutoff.date()} (latih sebelum, uji sesudah)',
        f'- Pesanan latih: {result["pesanan_latih"]} '
        f'({result["pesanan_latih_multi_menu"]} berisi >= 2 menu)',
        f'- Pesanan uji berisi >= 2 menu: {result["pesanan_uji_multi_menu"]}',
        f'- Pasangan pembelian bersama (muncul >= {CO_PURCHASE_MIN_PAIR} kali): '
        f'{result["pasangan_pembelian_bersama"]}',
        '',
        '| Varian | Uji | HitRate@3 | HitRate@5 | Cakupan katalog |',
        '|---|---|---|---|---|',
    ]
    for name, row in result['hasil'].items():
        lines.append(
            f'| {name} | {row["uji"]} | {row["hit_rate@3"]} | {row["hit_rate@5"]} | '
            f'{row["cakupan_katalog"]} |'
        )
    lines += [
        '',
        'Kurasi pemilik tidak ikut diuji (bukan dipelajari dari data). Nilai ini menjawab',
        '"seberapa sering menu yang akhirnya dipesan ada di daftar"; dampak ke penjualan',
        'tetap dinilai dari perbandingan holdout di dasbor.',
    ]
    return '\n'.join(lines) + '\n'


def main() -> int:
    parser = argparse.ArgumentParser(description='Evaluasi offline rekomendasi.')
    parser.add_argument('pesanan', type=Path, help='CSV ekspor pesanan (lihat docstring)')
    parser.add_argument('--batas', required=True, help='Tanggal batas latih/uji, YYYY-MM-DD')
    parser.add_argument('--keluar', type=Path, default=None, help='Tulis laporan Markdown')
    args = parser.parse_args()

    orders, menus = load_orders(args.pesanan)
    cutoff = datetime.fromisoformat(args.batas)
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=next(iter(orders.values()))['at'].tzinfo)
    result = evaluate(orders, menus, cutoff)
    text = report_markdown(result, cutoff)
    if args.keluar:
        args.keluar.write_text(text, encoding='utf-8')
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
