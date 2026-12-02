"""Validasi statis set evaluasi terhadap fixture konteks.

Memastikan setiap skenario memakai nama menu dan opsi yang ada, keranjang yang
diharapkan memenuhi aturan opsi dan batas jumlah Nest, serta hanya memakai kunci
yang dikenal runner. Jalankan setiap kali scenarios.yaml atau fixture berubah:

    python evals/check_scenarios.py [scenarios.yaml] [fixtures/context.mock.json]
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import yaml

HERE = Path(__file__).parent
SCENARIO_KEYS = {
    'id',
    'kategori',
    'deskripsi',
    'konteks',
    'keranjang_awal',
    'giliran',
    'keranjang_akhir',
    'tidak_boleh',
    'rekomendasi',
}
RECOMMENDATION_KEYS = {'pendamping', 'andalan', 'mati'}
TURN_KEYS = {'pengguna', 'aksi_ui', 'harap'}
EXPECT_KEYS = {
    'keranjang_berubah',
    'tombol_cepat',
    'kartu_menu',
    'keluhan',
    'bertanya',
    'menjawab',
    'tidak_boleh',
}
# Sama dengan ComplaintCategory di app/chatbot/tools.py (skrip ini tidak mengimpor app).
COMPLAINT_CATEGORIES = {'lama', 'salah_pesanan', 'kualitas_makanan', 'pelayanan', 'lainnya'}
CARD_KEYS = {
    'min',
    'max',
    'berisi',
    'berisi_salah_satu',
    'tidak_berisi',
    'hanya_dari_terlaris',
}
LINE_KEYS = {'menu', 'jumlah', 'opsi', 'catatan'}
MAX_CARDS = 5
MAX_LINE_QUANTITY = 20
MAX_LINES = 30
MAX_TOTAL_QUANTITY = 100
MIN_SCENARIOS = 30


def main() -> int:
    scenarios_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'scenarios.yaml'
    context_path = (
        Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / 'fixtures' / 'context.mock.json'
    )
    context = json.loads(context_path.read_text())
    scenarios = yaml.safe_load(scenarios_path.read_text())
    menu = {item['name']: item for category in context['categories'] for item in category['items']}
    errors: list[str] = []

    if not isinstance(scenarios, list) or len(scenarios) < MIN_SCENARIOS:
        errors.append(f'set evaluasi minimal {MIN_SCENARIOS} skenario')
        scenarios = scenarios if isinstance(scenarios, list) else []
    duplicates = [i for i, n in Counter(s.get('id') for s in scenarios).items() if n > 1]
    if duplicates:
        errors.append(f'id ganda: {duplicates}')

    for scenario in scenarios:
        check_scenario(scenario, menu, errors)

    if errors:
        print('\n'.join(errors))
        print(f'\n{len(errors)} masalah ditemukan.')
        return 1
    categories = Counter(s['kategori'] for s in scenarios)
    print(f'{len(scenarios)} skenario valid, {len(categories)} kategori:')
    for name, count in sorted(categories.items()):
        print(f'  {name}: {count}')
    return 0


def check_scenario(scenario: dict, menu: dict, errors: list[str]) -> None:
    sid = scenario.get('id', '?')
    report = lambda message: errors.append(f'{sid}: {message}')  # noqa: E731
    unknown = set(scenario) - SCENARIO_KEYS
    if unknown:
        report(f'kunci tidak dikenal {sorted(unknown)}')
    if not scenario.get('kategori'):
        report('kategori wajib diisi')
    turns = scenario.get('giliran') or []
    if not turns:
        report('minimal satu giliran')

    config = scenario.get('rekomendasi')
    if config is not None:
        if not isinstance(config, dict) or set(config) - RECOMMENDATION_KEYS:
            report(f'rekomendasi tidak valid: kunci {sorted(RECOMMENDATION_KEYS)}')
        else:
            names = [*config.get('andalan', [])]
            for anchor, others in (config.get('pendamping') or {}).items():
                names += [anchor, *others]
            for name in names:
                if name not in menu:
                    report(f'rekomendasi: menu tidak dikenal {name!r}')

    for label in ('keranjang_awal', 'keranjang_akhir'):
        if label in scenario:
            check_cart(scenario[label] or [], menu, f'{label}', report)

    for index, turn in enumerate(turns, start=1):
        where = f'giliran {index}'
        unknown = set(turn) - TURN_KEYS
        if unknown:
            report(f'{where}: kunci tidak dikenal {sorted(unknown)}')
        if not str(turn.get('pengguna', '')).strip():
            report(f'{where}: pesan pengguna wajib diisi')
        for op in turn.get('aksi_ui') or []:
            if op.get('op') not in {'tambah', 'hapus'}:
                report(f'{where}: aksi_ui op harus tambah atau hapus')
            if op.get('menu') not in menu:
                report(f'{where}: aksi_ui menu tidak dikenal {op.get("menu")!r}')
            elif op.get('op') == 'tambah':
                check_cart([{k: v for k, v in op.items() if k != 'op'}], menu, where, report)
        check_expectation(turn.get('harap') or {}, menu, where, report)


def check_cart(lines: list, menu: dict, where: str, report) -> None:
    if len(lines) > MAX_LINES:
        report(f'{where}: lebih dari {MAX_LINES} baris')
    if sum(line.get('jumlah', 0) for line in lines) > MAX_TOTAL_QUANTITY:
        report(f'{where}: total jumlah lebih dari {MAX_TOTAL_QUANTITY}')
    for line in lines:
        unknown = set(line) - LINE_KEYS
        if unknown:
            report(f'{where}: kunci baris tidak dikenal {sorted(unknown)}')
        name = line.get('menu')
        item = menu.get(name)
        if not item:
            report(f'{where}: menu tidak dikenal {name!r}')
            continue
        if not item['effectiveAvailable']:
            report(f'{where}: {name} sedang habis, tidak boleh ada di keranjang')
        quantity = line.get('jumlah')
        if not isinstance(quantity, int) or not 1 <= quantity <= MAX_LINE_QUANTITY:
            report(f'{where}: jumlah {name} harus 1-{MAX_LINE_QUANTITY}')
        chosen = list(line.get('opsi') or [])
        choice_group = {
            choice['name']: group['name']
            for group in item['optionGroups']
            for choice in group['choices']
        }
        for choice in chosen:
            if choice not in choice_group:
                report(f'{where}: opsi {choice!r} tidak ada di {name}')
        for group in item['optionGroups']:
            count = sum(1 for choice in chosen if choice_group.get(choice) == group['name'])
            if not group['minSelections'] <= count <= group['maxSelections']:
                report(
                    f'{where}: {name} grup {group["name"]!r} butuh '
                    f'{group["minSelections"]}-{group["maxSelections"]} pilihan, ada {count}'
                )


def check_expectation(expect: dict, menu: dict, where: str, report) -> None:
    unknown = set(expect) - EXPECT_KEYS
    if unknown:
        report(f'{where}: kunci harap tidak dikenal {sorted(unknown)}')
    complaint = expect.get('keluhan')
    if isinstance(complaint, dict):
        wrong = set(complaint.get('kategori', [])) - COMPLAINT_CATEGORIES
        if wrong or set(complaint) - {'kategori'}:
            report(f'{where}: keluhan tidak valid {complaint}')
    elif complaint is not None and not isinstance(complaint, bool):
        report(f'{where}: keluhan harus true, false, atau {{kategori: [...]}}')
    cards = expect.get('kartu_menu')
    if cards is None or cards is False:
        return
    if not isinstance(cards, dict):
        report(f'{where}: kartu_menu harus false atau objek')
        return
    unknown = set(cards) - CARD_KEYS
    if unknown:
        report(f'{where}: kunci kartu_menu tidak dikenal {sorted(unknown)}')
    low, high = cards.get('min', 1), cards.get('max', MAX_CARDS)
    if not 0 <= low <= high <= MAX_CARDS:
        report(f'{where}: rentang kartu harus 0 <= min <= max <= {MAX_CARDS}')
    for key in ('berisi', 'berisi_salah_satu', 'tidak_berisi'):
        for name in cards.get(key) or []:
            if name not in menu:
                report(f'{where}: kartu_menu.{key} menu tidak dikenal {name!r}')
            elif key != 'tidak_berisi' and not menu[name]['effectiveAvailable']:
                report(f'{where}: kartu_menu.{key} berisi menu habis {name!r}')


if __name__ == '__main__':
    sys.exit(main())
