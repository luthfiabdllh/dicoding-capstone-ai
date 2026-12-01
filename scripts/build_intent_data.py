"""Bangun data intent: menu ringkas, data latih dari templat, dan set uji untuk pelabel.

Contoh:
    .venv/bin/python scripts/build_intent_data.py menu \\
        --master ../dicoding-capstone-backend/src/database/factories/data/master-data.json
    .venv/bin/python scripts/build_intent_data.py latih
    .venv/bin/python scripts/build_intent_data.py uji \\
        --results evals/results/20261123-201303-deepseek-deepseek-flash.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.chatbot.intent import LABELS  # noqa: E402
from app.chatbot.intent_dataset import as_rows, generate, menu_from_master_data  # noqa: E402

DATA_DIR = REPO_ROOT / 'data' / 'intent'
MENU_PATH = DATA_DIR / 'menu_banyu_bening.json'
TRAIN_PATH = DATA_DIR / 'latih_templat.csv'
TEST_PATH = DATA_DIR / 'uji.csv'
EVAL_LABELS_PATH = DATA_DIR / 'uji_evals_label.csv'
EXTRA_TEST_PATH = DATA_DIR / 'uji_tambahan.csv'
SCENARIOS_PATH = REPO_ROOT / 'evals' / 'scenarios.yaml'
TEST_COLUMNS = [
    'id',
    'sumber',
    'sebelumnya',
    'pesan',
    'label_draf',
    'label_pelabel_1',
    'label_pelabel_2',
    'label_final',
    'catatan',
    'catatan_pelabel',
]
# Kolom isian manusia; dipertahankan saat `uji` dibangun ulang.
HUMAN_COLUMNS = ['label_pelabel_1', 'label_pelabel_2', 'label_final', 'catatan_pelabel']


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def build_menu(master_path: Path) -> None:
    master = json.loads(master_path.read_text(encoding='utf-8'))
    menu = menu_from_master_data(master)
    MENU_PATH.write_text(json.dumps(menu, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(
        f'{MENU_PATH.relative_to(REPO_ROOT)}: {len(menu["makanan"])} makanan, '
        f'{len(menu["minuman"])} minuman, {len(menu["kategori"])} kategori'
    )


def build_train(per_label: int, seed: int) -> None:
    menu = json.loads(MENU_PATH.read_text(encoding='utf-8'))
    rows = as_rows(generate(menu, per_label, seed=seed))
    _write_csv(TRAIN_PATH, rows, list(rows[0]))
    labels = Counter(row['label'] for row in rows)
    javanese = sum(row['bahasa'] == 'jw' for row in rows)
    print(
        f'{TRAIN_PATH.relative_to(REPO_ROOT)}: {len(rows)} baris, '
        f'{len({row["templat"] for row in rows})} templat, jawa {javanese / len(rows):.0%}'
    )
    for label in LABELS:
        print(f'  {label}: {labels[label]}')


def _eval_turns(results_path: Path, labeled: set[str]) -> list[dict]:
    """Giliran skenario evals beserta balasan asisten sebelumnya dari transkrip hasil evals."""
    scenarios = yaml.safe_load(SCENARIOS_PATH.read_text(encoding='utf-8'))
    results = json.loads(results_path.read_text(encoding='utf-8'))
    transcripts = {item['id']: item['transkrip'] for item in results['skenario']}
    turns = []
    for scenario in scenarios:
        transcript = transcripts.get(scenario['id'])
        if transcript is None and not any(
            turn_id.startswith(f'{scenario["id"]}.') for turn_id in labeled
        ):
            continue  # skenario baru di luar set uji v1
        if transcript is None:
            raise SystemExit(f'Transkrip {scenario["id"]} tidak ada di {results_path}')
        previous = ''
        for index, turn in enumerate(scenario['giliran'], start=1):
            turns.append(
                {
                    'id': f'{scenario["id"]}.{index}',
                    'sumber': f'evals:{scenario["kategori"]}',
                    'sebelumnya': previous,
                    'pesan': turn['pengguna'],
                }
            )
            previous = transcript[index - 1]['asisten'] if index <= len(transcript) else ''
    return turns


def build_test(results_path: Path) -> None:
    drafts = {row['id']: row for row in _read_csv(EVAL_LABELS_PATH)}
    rows, skipped = [], []
    for turn in _eval_turns(results_path, set(drafts)):
        draft = drafts.get(turn['id'])
        if draft is None:
            # Set uji v1 dibekukan di skenario yang sudah berlabel draf (E01-E56); skenario
            # baru tidak masuk agar file pelabel yang sudah dibagikan tetap berlaku.
            skipped.append(turn['id'])
            continue
        rows.append({**turn, 'label_draf': draft['label_draf'], 'catatan': draft['catatan']})
    if skipped:
        print(f'  giliran evals tanpa label draf, tidak masuk set uji: {", ".join(skipped)}')
    for extra in _read_csv(EXTRA_TEST_PATH):
        rows.append({**extra, 'sumber': 'tambahan'})
    unknown = [row['id'] for row in rows if row['label_draf'] not in LABELS]
    if unknown:
        raise SystemExit(f'Label draf tidak dikenal: {", ".join(unknown)}')
    existing = {row['id']: row for row in _read_csv(TEST_PATH)} if TEST_PATH.exists() else {}
    kept = 0
    for row in rows:
        previous = existing.get(row['id'], {})
        # Label pelabel hanya dipertahankan bila pesan dan konteksnya tidak berubah.
        same = (previous.get('pesan'), previous.get('sebelumnya')) == (
            row['pesan'],
            row['sebelumnya'],
        )
        for column in HUMAN_COLUMNS:
            row[column] = previous.get(column, '') if same else ''
        kept += same and any(row[column] for column in HUMAN_COLUMNS)
    _write_csv(TEST_PATH, rows, TEST_COLUMNS)
    if kept:
        print(f'  isian pelabel dipertahankan untuk {kept} baris')

    labels = Counter(row['label_draf'] for row in rows)
    print(f'{TEST_PATH.relative_to(REPO_ROOT)}: {len(rows)} baris')
    for label in LABELS:
        print(f'  {label}: {labels[label]}')
    if TRAIN_PATH.exists():
        train = {row['pesan'].lower().strip() for row in _read_csv(TRAIN_PATH)}
        same = [row['id'] for row in rows if row['pesan'].lower().strip() in train]
        print(f'  pesan uji yang persis ada di data latih: {len(same)} {same[:10]}')


def main() -> int:
    parser = argparse.ArgumentParser(description='Bangun data intent.')
    commands = parser.add_subparsers(dest='command', required=True)
    menu = commands.add_parser('menu', help='Menu ringkas dari master-data.json backend')
    menu.add_argument('--master', type=Path, required=True)
    train = commands.add_parser('latih', help='Data latih dari templat')
    train.add_argument('--per-label', type=int, default=450)
    train.add_argument('--seed', type=int, default=42)
    test = commands.add_parser('uji', help='Set uji dari skenario evals + kasus tambahan')
    test.add_argument('--results', type=Path, required=True, help='Hasil evals lengkap (JSON)')
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.command == 'menu':
        build_menu(args.master)
    elif args.command == 'latih':
        build_train(args.per_label, args.seed)
    else:
        build_test(args.results)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
