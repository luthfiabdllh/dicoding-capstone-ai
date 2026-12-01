"""Pelabelan set uji intent oleh dua pelabel tim DS (rencana-intent.md Fase M).

    .venv/bin/python scripts/intent_labeling.py siapkan   # dua file untuk pelabel
    .venv/bin/python scripts/intent_labeling.py gabung    # isi uji.csv, kappa, daftar perbedaan

File pelabel tidak memuat label draf, id asli, atau sumber baris, dan urutannya diacak
berbeda untuk tiap pelabel. Kolom `label` boleh diisi nama label atau angka 1-6.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import sys
from collections import Counter
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_intent_data import TEST_COLUMNS, TEST_PATH  # noqa: E402

WORK_DIR = REPO_ROOT / 'data' / 'intent' / 'pelabelan'
LABELER_FILES = {1: WORK_DIR / 'pelabel_1.csv', 2: WORK_DIR / 'pelabel_2.csv'}
DIFF_PATH = WORK_DIR / 'perbedaan.csv'
# Urutan angka pintasan, sama dengan PETUNJUK.md.
NUMBERED = [
    'pemesanan',
    'tanya_menu',
    'info_resto',
    'keluhan',
    'sapaan_penutup',
    'di_luar_topik',
]
LABELER_COLUMNS = [
    'no',
    'kunci',
    'balasan_asisten_sebelumnya',
    'pesan_pelanggan',
    'label',
    'catatan',
]
GUIDE = """# Petunjuk pelabelan set uji intent

Baca dulu `docs/intent/pedoman-pelabelan.md` (definisi, prioritas, kasus ambigu).

1. Buka file milikmu (`pelabel_1.csv` atau `pelabel_2.csv`) di Google Sheets
   (File > Impor > Unggah, pemisah koma). Di Excel: Data > From Text/CSV, encoding UTF-8.
2. Untuk tiap baris, baca `balasan_asisten_sebelumnya` lalu `pesan_pelanggan`.
3. Isi kolom `label` dengan nama label atau angka:

| Angka | Label |
|---|---|
{table}

4. Ragu? Tetap pilih label terbaik dan tulis alasannya di `catatan`.
5. Kerjakan sendiri: jangan melihat file pelabel lain dan jangan berdiskusi sebelum selesai.
6. Simpan kembali sebagai CSV dengan nama yang sama di folder ini, lalu jalankan
   `.venv/bin/python scripts/intent_labeling.py gabung`.
"""


def _key(row_id: str) -> str:
    return hashlib.sha256(row_id.encode()).hexdigest()[:8]


def _read(path: Path) -> list[dict]:
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def _write(path: Path, rows: list[dict], columns: list[str], *, bom: bool = False) -> None:
    with path.open('w', newline='', encoding='utf-8-sig' if bom else 'utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def parse_label(value: str) -> str | None:
    """Nama label atau angka 1-6; None bila kosong; ValueError bila tidak dikenal."""
    text = value.strip().lower().replace(' ', '_')
    if not text:
        return None
    if text.isdigit() and 1 <= int(text) <= len(NUMBERED):
        return NUMBERED[int(text) - 1]
    if text in NUMBERED:
        return text
    raise ValueError(value)


def prepare(force: bool) -> None:
    for path in LABELER_FILES.values():
        if path.exists() and not force and any(row['label'].strip() for row in _read(path)):
            raise SystemExit(f'{path.name} sudah berisi label. Pakai --paksa untuk menimpanya.')
    rows = _read(TEST_PATH)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    for labeler, path in LABELER_FILES.items():
        shuffled = list(rows)
        random.Random(1000 + labeler).shuffle(shuffled)
        out = [
            {
                'no': index,
                'kunci': _key(row['id']),
                'balasan_asisten_sebelumnya': row['sebelumnya'],
                'pesan_pelanggan': row['pesan'],
                'label': '',
                'catatan': '',
            }
            for index, row in enumerate(shuffled, start=1)
        ]
        _write(path, out, LABELER_COLUMNS, bom=True)
        print(f'{path.relative_to(REPO_ROOT)}: {len(out)} baris')
    table = '\n'.join(f'| {i} | `{label}` |' for i, label in enumerate(NUMBERED, start=1))
    (WORK_DIR / 'PETUNJUK.md').write_text(GUIDE.format(table=table), encoding='utf-8')
    print(f'{(WORK_DIR / "PETUNJUK.md").relative_to(REPO_ROOT)}')


def _labeler_answers(labeler: int, keys: dict[str, str]) -> tuple[dict, dict, list[str]]:
    path = LABELER_FILES[labeler]
    labels, notes, problems = {}, {}, []
    for row in _read(path):
        row_id = keys.get(row['kunci'])
        if row_id is None:
            problems.append(f'{path.name} no {row["no"]}: kunci {row["kunci"]} tidak dikenal')
            continue
        try:
            label = parse_label(row['label'])
        except ValueError:
            problems.append(f'{path.name} no {row["no"]}: label "{row["label"]}" tidak dikenal')
            continue
        if label:
            labels[row_id] = label
        if row['catatan'].strip():
            notes[row_id] = row['catatan'].strip()
    return labels, notes, problems


def merge() -> None:
    rows = _read(TEST_PATH)
    keys = {_key(row['id']): row['id'] for row in rows}
    answers, notes, problems = {}, {}, []
    for labeler in LABELER_FILES:
        answers[labeler], notes[labeler], found = _labeler_answers(labeler, keys)
        problems += found
    if problems:
        print('Perbaiki dulu:', *problems, sep='\n  - ', file=sys.stderr)
        raise SystemExit(1)

    diffs = []
    for row in rows:
        first, second = answers[1].get(row['id'], ''), answers[2].get(row['id'], '')
        row['label_pelabel_1'], row['label_pelabel_2'] = first, second
        row_notes = [f'P{n}: {notes[n][row["id"]]}' for n in (1, 2) if row['id'] in notes[n]]
        row['catatan_pelabel'] = ' | '.join(row_notes)
        if first and second and first == second:
            row['label_final'] = first
        elif first and second:
            # Selisih diputuskan bersama: `label_final` diisi manual di uji.csv setelah
            # dibahas, dan isian itu tidak ditimpa oleh `gabung` berikutnya.
            diffs.append(
                {
                    'id': row['id'],
                    'sebelumnya': row['sebelumnya'],
                    'pesan': row['pesan'],
                    'pelabel_1': first,
                    'pelabel_2': second,
                    'label_draf': row['label_draf'],
                    'catatan_pelabel': row['catatan_pelabel'],
                }
            )
    _write(TEST_PATH, rows, TEST_COLUMNS)
    _write(
        DIFF_PATH,
        diffs,
        ['id', 'sebelumnya', 'pesan', 'pelabel_1', 'pelabel_2', 'label_draf', 'catatan_pelabel'],
        bom=True,
    )

    total = len(rows)
    both = [row for row in rows if row['label_pelabel_1'] and row['label_pelabel_2']]
    print(
        f'terisi: pelabel 1 {len(answers[1])}/{total}, pelabel 2 {len(answers[2])}/{total}, '
        f'keduanya {len(both)}/{total}'
    )
    if not both:
        return
    first = [row['label_pelabel_1'] for row in both]
    second = [row['label_pelabel_2'] for row in both]
    agree = sum(a == b for a, b in zip(first, second, strict=True))
    kappa = cohen_kappa_score(first, second, labels=NUMBERED)
    print(f'sepakat {agree}/{len(both)} ({agree / len(both):.0%}), Cohen kappa {kappa:.3f}')
    print('  target kappa >= 0,7' + (' TERCAPAI' if kappa >= 0.7 else ' BELUM: perjelas pedoman'))
    for labeler, labels in ((1, first), (2, second)):
        draft = [row['label_draf'] for row in both]
        same = sum(a == b for a, b in zip(labels, draft, strict=True))
        print(f'  pelabel {labeler} vs label draf: sama {same}/{len(both)}')
    pairs = Counter((a, b) for a, b in zip(first, second, strict=True) if a != b)
    for (a, b), count in pairs.most_common(8):
        print(f'  beda: pelabel 1 {a} / pelabel 2 {b}: {count}')
    resolved = sum(bool(row['label_final']) for row in rows)
    print(f'label_final terisi {resolved}/{total}; {len(diffs)} perbedaan di {DIFF_PATH.name}')


def main() -> int:
    parser = argparse.ArgumentParser(description='Pelabelan set uji intent.')
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('siapkan', help='Buat file untuk dua pelabel')
    prep.add_argument('--paksa', action='store_true', help='Timpa file yang sudah berisi label')
    commands.add_parser('gabung', help='Gabungkan isian pelabel ke uji.csv dan hitung kappa')
    args = parser.parse_args()
    if args.command == 'siapkan':
        prepare(args.paksa)
    else:
        merge()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
