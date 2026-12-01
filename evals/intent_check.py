"""Gerbang akurasi label intent pada giliran evals (rencana-intent.md).

Label benar diambil dari `data/intent/uji.csv` (id `E01.1` = skenario E01 giliran 1):
`label_final` dua pelabel tim DS bila sudah lengkap, selain itu `label_draf`. Prediksi
dihitung dengan alur produksi (aturan tool, model, LLM) dari tool dan balasan giliran itu,
sehingga perubahan prompt yang menggeser pemanggilan tool ikut tertangkap.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

TEST_PATH = Path(__file__).resolve().parent.parent / 'data' / 'intent' / 'uji.csv'
MIN_ACCURACY = 0.90
MIN_KELUHAN_RECALL = 0.90


def load_expected(path: Path = TEST_PATH) -> tuple[dict[str, str], str]:
    with path.open(newline='', encoding='utf-8') as handle:
        rows = [row for row in csv.DictReader(handle) if row['sumber'].startswith('evals:')]
    human = rows and all(row.get('label_pelabel_1') and row.get('label_pelabel_2') for row in rows)
    if human:
        return (
            {row['id']: row['label_final'] for row in rows if row.get('label_final')},
            'label final tim DS',
        )
    return {row['id']: row['label_draf'] for row in rows}, 'label draf (belum dilabeli tim DS)'


def score(predictions: dict[str, str | None], expected: dict[str, str], source: str) -> dict:
    """Akurasi alur lengkap pada giliran yang punya label; tanpa label = salah."""
    scored = {turn: label for turn, label in predictions.items() if turn in expected}
    if not scored:
        return {'dinilai': 0, 'lulus': None, 'sumber_label': source}
    correct = sum(label == expected[turn] for turn, label in scored.items())
    keluhan = [turn for turn in scored if expected[turn] == 'keluhan']
    recall = sum(scored[turn] == 'keluhan' for turn in keluhan) / len(keluhan) if keluhan else None
    accuracy = correct / len(scored)
    per_class = {}
    for label in sorted(set(expected[turn] for turn in scored)):
        turns = [turn for turn in scored if expected[turn] == label]
        per_class[label] = {
            'benar': sum(scored[turn] == label for turn in turns),
            'jumlah': len(turns),
        }
    wrong = [
        {'giliran': turn, 'benar': expected[turn], 'prediksi': label}
        for turn, label in sorted(scored.items())
        if label != expected[turn]
    ]
    return {
        'dinilai': len(scored),
        'akurasi': round(accuracy, 4),
        'recall_keluhan': None if recall is None else round(recall, 3),
        'per_kelas': per_class,
        'pasangan_salah': Counter(f'{w["benar"]} -> {w["prediksi"]}' for w in wrong).most_common(
            10
        ),
        'salah': wrong,
        'sumber_label': source,
        'lulus': accuracy >= MIN_ACCURACY and (recall is None or recall >= MIN_KELUHAN_RECALL),
    }
