"""Validasi mingguan label intent di produksi (rencana-intent.md Fase V).

    DATABASE_URL=... .venv/bin/python scripts/intent_review.py ambil --minggu 2026-W50
    .venv/bin/python scripts/intent_review.py gabung --minggu 2026-W50
    .venv/bin/python scripts/intent_review.py status

`ambil` mengambil sampel dari `chatbot.intent_review_queue`: contoh `acak` (dasar estimasi
akurasi, tidak bias) dan contoh `sulit` (jatuh ke LLM atau model kurang yakin). Hasilnya dua
file pelabel tanpa label produksi, urutan diacak berbeda. `gabung` menghitung kesepakatan
pelabel, akurasi label produksi, dan menilai kriteria lepas beta.

Folder `data/intent/validasi/` berisi pesan pelanggan (disamarkan) dan tidak di-commit;
hanya angka di `docs/intent/validasi-mingguan.md` yang masuk repo.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from sklearn.metrics import cohen_kappa_score

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.intent_labeling import (  # noqa: E402
    GUIDE,
    LABELER_COLUMNS,
    NUMBERED,
    parse_label,
)

WORK_ROOT = REPO_ROOT / 'data' / 'intent' / 'validasi'
SUMMARY_PATH = REPO_ROOT / 'docs' / 'intent' / 'validasi-mingguan.md'
# Angka saja (tanpa pesan pelanggan), jadi aman di-commit.
HISTORY_PATH = REPO_ROOT / 'docs' / 'intent' / 'validasi-mingguan.json'
# Kriteria lepas beta (rencana-intent.md Fase V).
TARGET_ACCURACY = 0.90
TARGET_KELUHAN_RECALL = 0.90
WEEKS_REQUIRED = 2
MIN_RANDOM = 60
SAMPLE_COLUMNS = [
    'kunci',
    'id',
    'tenant_id',
    'session_id',
    'alasan',
    'sebelumnya',
    'pesan',
    'label_produksi',
    'sumber',
    'label_model',
    'yakin_model',
    'label_llm',
    'label_pelabel_1',
    'label_pelabel_2',
    'label_final',
    'catatan_pelabel',
]


def week_range(week: str, timezone: str) -> tuple[datetime, datetime]:
    """Senin 00.00 sampai Senin berikutnya di zona waktu restoran, untuk `2026-W50`."""
    year, number = week.split('-W')
    start = date.fromisocalendar(int(year), int(number), 1)
    zone = ZoneInfo(timezone)
    begin = datetime.combine(start, datetime.min.time(), zone)
    return begin, begin + timedelta(days=7)


def week_dir(week: str) -> Path:
    return WORK_ROOT / week


def _key(row_id: str) -> str:
    return hashlib.sha256(f'validasi:{row_id}'.encode()).hexdigest()[:8]


def _read(path: Path) -> list[dict]:
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def _write(path: Path, rows: list[dict], columns: list[str], *, bom: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig' if bom else 'utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


async def fetch_queue(database_url: str, start: datetime, end: datetime) -> list[dict]:
    from sqlalchemy import text

    from app.chatbot.db import create_engine

    engine = create_engine(database_url)
    try:
        async with engine.connect() as connection:
            rows = await connection.execute(
                text(
                    """
                    SELECT id, tenant_id, session_id, reason, previous, message, intent,
                           intent_source, model_intent, model_confidence, llm_intent
                    FROM chatbot.intent_review_queue
                    WHERE created_at >= :start AND created_at < :end
                    ORDER BY id
                    """
                ),
                {'start': start, 'end': end},
            )
            return [dict(row._mapping) for row in rows]
    finally:
        await engine.dispose()


def choose_sample(rows: list[dict], week: str, random_count: int, hard_count: int) -> list[dict]:
    """Sampel berulang (seed dari minggu): `acak` dulu karena dasar estimasi akurasi."""
    rng = random.Random(week)
    by_reason = {'acak': [], 'sulit': []}
    for row in rows:
        by_reason.setdefault(row['reason'], []).append(row)
    chosen = []
    for reason, count in (('acak', random_count), ('sulit', hard_count)):
        pool = list(by_reason.get(reason, []))
        rng.shuffle(pool)
        chosen += pool[:count]
    return chosen


def prepare(week: str, rows: list[dict], random_count: int, hard_count: int, force: bool) -> None:
    directory = week_dir(week)
    sample_path = directory / 'sampel.csv'
    if sample_path.exists() and not force:
        raise SystemExit(f'{sample_path} sudah ada. Pakai --paksa untuk mengambil ulang.')
    chosen = choose_sample(rows, week, random_count, hard_count)
    if not chosen:
        raise SystemExit('Antrean contoh kosong untuk minggu ini.')
    sample = [
        {
            'kunci': _key(str(row['id'])),
            'id': row['id'],
            'tenant_id': row['tenant_id'],
            'session_id': row['session_id'],
            'alasan': row['reason'],
            'sebelumnya': row['previous'],
            'pesan': row['message'],
            'label_produksi': row['intent'],
            'sumber': row['intent_source'],
            'label_model': row['model_intent'] or '',
            'yakin_model': '' if row['model_confidence'] is None else row['model_confidence'],
            'label_llm': row['llm_intent'] or '',
        }
        for row in chosen
    ]
    _write(sample_path, sample, SAMPLE_COLUMNS)
    for labeler in (1, 2):
        shuffled = list(sample)
        random.Random(f'{week}-{labeler}').shuffle(shuffled)
        out = [
            {
                'no': index,
                'kunci': row['kunci'],
                'balasan_asisten_sebelumnya': row['sebelumnya'],
                'pesan_pelanggan': row['pesan'],
                'label': '',
                'catatan': '',
            }
            for index, row in enumerate(shuffled, start=1)
        ]
        _write(directory / f'pelabel_{labeler}.csv', out, LABELER_COLUMNS, bom=True)
    table = '\n'.join(f'| {i} | `{label}` |' for i, label in enumerate(NUMBERED, start=1))
    (directory / 'PETUNJUK.md').write_text(GUIDE.format(table=table), encoding='utf-8')
    reasons = Counter(row['alasan'] for row in sample)
    print(f'{directory.relative_to(REPO_ROOT)}: {len(sample)} baris {dict(reasons)}')
    if reasons['acak'] < MIN_RANDOM:
        print(
            f'  PERINGATAN: sampel acak {reasons["acak"]} < {MIN_RANDOM}; estimasi akurasi '
            'minggu ini lebar. Naikkan INTENT_REVIEW_SAMPLE_RATE bila trafik kecil.'
        )


def wilson(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Interval kepercayaan 95% untuk proporsi; jujur untuk sampel kecil."""
    if not total:
        return 0.0, 0.0
    p = correct / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _labeler(path: Path, keys: set[str]) -> tuple[dict, dict, list[str]]:
    labels, notes, problems = {}, {}, []
    for row in _read(path):
        if row['kunci'] not in keys:
            problems.append(f'{path.name} no {row["no"]}: kunci tidak dikenal')
            continue
        try:
            label = parse_label(row['label'])
        except ValueError:
            problems.append(f'{path.name} no {row["no"]}: label "{row["label"]}" tidak dikenal')
            continue
        if label:
            labels[row['kunci']] = label
        if row['catatan'].strip():
            notes[row['kunci']] = row['catatan'].strip()
    return labels, notes, problems


def evaluate(sample: list[dict]) -> dict:
    """Akurasi label produksi terhadap `label_final`; estimasi utama dari sampel acak."""
    final = [row for row in sample if row['label_final']]
    both = [row for row in sample if row['label_pelabel_1'] and row['label_pelabel_2']]
    result: dict = {
        'sampel': len(sample),
        'berlabel_final': len(final),
        'dua_pelabel': len(both),
    }
    if both:
        first = [row['label_pelabel_1'] for row in both]
        second = [row['label_pelabel_2'] for row in both]
        # Tidak terdefinisi bila semua baris berlabel sama; dicatat kosong, bukan NaN.
        result['kappa'] = (
            round(float(cohen_kappa_score(first, second, labels=NUMBERED)), 3)
            if len(set(first + second)) > 1
            else None
        )
    random_rows = [row for row in final if row['alasan'] == 'acak']
    correct = sum(row['label_produksi'] == row['label_final'] for row in random_rows)
    low, high = wilson(correct, len(random_rows))
    result['acak'] = {
        'jumlah': len(random_rows),
        'akurasi': round(correct / len(random_rows), 3) if random_rows else None,
        'ci95': [round(low, 3), round(high, 3)],
    }
    keluhan = [row for row in final if row['label_final'] == 'keluhan']
    result['recall_keluhan'] = (
        round(sum(row['label_produksi'] == 'keluhan' for row in keluhan) / len(keluhan), 3)
        if keluhan
        else None
    )
    result['jumlah_keluhan'] = len(keluhan)
    per_source = {}
    for source in ('aturan', 'model', 'llm'):
        rows = [row for row in final if row['sumber'] == source]
        if rows:
            per_source[source] = {
                'jumlah': len(rows),
                'akurasi': round(
                    sum(row['label_produksi'] == row['label_final'] for row in rows) / len(rows), 3
                ),
            }
    result['per_sumber'] = per_source
    # Pada kasus sulit: seandainya hanya model (tanpa LLM), berapa yang benar.
    hard = [row for row in final if row['alasan'] == 'sulit' and row['label_model']]
    if hard:
        result['sulit_model_saja'] = round(
            sum(row['label_model'] == row['label_final'] for row in hard) / len(hard), 3
        )
    result['salah'] = Counter(
        f'{row["label_final"]} -> {row["label_produksi"]}'
        for row in final
        if row['label_produksi'] != row['label_final']
    ).most_common(8)
    return result


def passes(result: dict) -> bool:
    accuracy = result['acak']['akurasi']
    recall = result['recall_keluhan']
    return (
        accuracy is not None
        and accuracy >= TARGET_ACCURACY
        and result['acak']['jumlah'] >= MIN_RANDOM
        and (recall is None or recall >= TARGET_KELUHAN_RECALL)
    )


def beta_ready(history: dict) -> bool:
    """Lepas beta bila minggu-minggu terakhir yang sudah dinilai lulus berturut-turut."""
    weeks = sorted(history)[-WEEKS_REQUIRED:]
    return len(weeks) == WEEKS_REQUIRED and all(history[week]['lulus'] for week in weeks)


def merge(week: str) -> dict:
    directory = week_dir(week)
    sample = _read(directory / 'sampel.csv')
    keys = {row['kunci'] for row in sample}
    answers, notes, problems = {}, {}, []
    for labeler in (1, 2):
        answers[labeler], notes[labeler], found = _labeler(
            directory / f'pelabel_{labeler}.csv', keys
        )
        problems += found
    if problems:
        print('Perbaiki dulu:', *problems, sep='\n  - ', file=sys.stderr)
        raise SystemExit(1)
    diffs = []
    for row in sample:
        first, second = answers[1].get(row['kunci'], ''), answers[2].get(row['kunci'], '')
        row['label_pelabel_1'], row['label_pelabel_2'] = first, second
        row['catatan_pelabel'] = ' | '.join(
            f'P{n}: {notes[n][row["kunci"]]}' for n in (1, 2) if row['kunci'] in notes[n]
        )
        if first and first == second:
            row['label_final'] = first
        elif first and second:
            # Diputuskan bersama lalu diisi manual di sampel.csv; tidak ditimpa gabung berikutnya.
            diffs.append(row)
    _write(directory / 'sampel.csv', sample, SAMPLE_COLUMNS)
    _write(directory / 'perbedaan.csv', diffs, SAMPLE_COLUMNS, bom=True)

    result = evaluate(sample)
    result['lulus'] = passes(result)
    history = json.loads(HISTORY_PATH.read_text()) if HISTORY_PATH.exists() else {}
    history[week] = {key: value for key, value in result.items() if key != 'salah'}
    HISTORY_PATH.write_text(json.dumps(history, indent=2, ensure_ascii=False) + '\n')
    write_summary(history)

    random_part = result['acak']
    print(
        f'{week}: {result["berlabel_final"]}/{result["sampel"]} berlabel final, '
        f'kappa {result.get("kappa")}, {len(diffs)} perbedaan di perbedaan.csv'
    )
    print(
        f'  akurasi acak {random_part["akurasi"]} (n={random_part["jumlah"]}, '
        f'CI95 {random_part["ci95"]}), recall keluhan {result["recall_keluhan"]} '
        f'(n={result["jumlah_keluhan"]})'
    )
    print(f'  per sumber {result["per_sumber"]}; salah tersering {result["salah"]}')
    print(f'  minggu ini {"LULUS" if result["lulus"] else "BELUM LULUS"}')
    if beta_ready(history):
        print('  KRITERIA LEPAS BETA TERPENUHI: set INTENT_BETA=false di layanan AI.')
    return result


def write_summary(history: dict) -> None:
    """Ringkasan angka saja (tanpa pesan pelanggan) untuk di-commit."""
    lines = [
        '# Validasi mingguan label intent',
        '',
        'Dibuat ulang oleh `scripts/intent_review.py gabung`. Akurasi dihitung dari sampel '
        '`acak` antrean contoh terhadap label final dua pelabel tim DS. Kriteria lepas beta: '
        f'akurasi ≥ {TARGET_ACCURACY:.0%} dengan minimal {MIN_RANDOM} sampel acak dan recall '
        f'keluhan ≥ {TARGET_KELUHAN_RECALL:.0%}, {WEEKS_REQUIRED} minggu berturut-turut.',
        '',
        '| Minggu | Sampel | Kappa | Akurasi acak (CI 95%) | Recall keluhan | Lulus |',
        '|---|---|---|---|---|---|',
    ]
    for week in sorted(history):
        row = history[week]
        part = row['acak']
        accuracy = (
            f'{part["akurasi"]:.1%} '
            f'({part["ci95"][0]:.0%}-{part["ci95"][1]:.0%}, n={part["jumlah"]})'
            if part['akurasi'] is not None
            else '-'
        )
        recall = '-' if row['recall_keluhan'] is None else f'{row["recall_keluhan"]:.0%}'
        lines.append(
            f'| {week} | {row["sampel"]} | {row.get("kappa", "-")} | {accuracy} | {recall} | '
            f'{"ya" if row["lulus"] else "tidak"} |'
        )
    lines += ['', f'Siap lepas beta: **{"ya" if beta_ready(history) else "belum"}**.', '']
    SUMMARY_PATH.write_text('\n'.join(lines), encoding='utf-8')


def export_real(output: Path) -> int:
    """Gabungkan sampel berlabel final semua minggu untuk melatih ulang (Fase V)."""
    rows = []
    for path in sorted(WORK_ROOT.glob('*/sampel.csv')):
        for row in _read(path):
            if row['label_final']:
                rows.append(
                    {
                        'sebelumnya': row['sebelumnya'],
                        'pesan': row['pesan'],
                        'label': row['label_final'],
                        'sesi': row['session_id'],
                        'minggu': path.parent.name,
                    }
                )
    _write(output, rows, ['sebelumnya', 'pesan', 'label', 'sesi', 'minggu'])
    print(f'{output}: {len(rows)} pesan nyata berlabel dari {len({r["sesi"] for r in rows})} sesi')
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description='Validasi mingguan label intent.')
    commands = parser.add_subparsers(dest='command', required=True)
    take = commands.add_parser('ambil', help='Ambil sampel minggu ini dari antrean contoh')
    take.add_argument('--minggu', required=True, help='Minggu ISO, mis. 2026-W50')
    take.add_argument('--zona', default='Asia/Jakarta')
    take.add_argument('--acak', type=int, default=70, help='Jumlah sampel acak')
    take.add_argument('--sulit', type=int, default=40, help='Jumlah contoh sulit')
    take.add_argument('--paksa', action='store_true')
    join = commands.add_parser('gabung', help='Gabungkan label pelabel dan hitung akurasi')
    join.add_argument('--minggu', required=True)
    commands.add_parser('status', help='Ringkasan semua minggu')
    export = commands.add_parser('ekspor', help='Data nyata berlabel untuk melatih ulang')
    export.add_argument('--keluar', type=Path, default=WORK_ROOT / 'nyata.csv')
    args = parser.parse_args()

    if args.command == 'ambil':
        from app.chatbot.config import Settings

        database_url = Settings().database_url
        if not database_url:
            raise SystemExit('Isi DATABASE_URL (role layanan chatbot, hanya-baca cukup).')
        start, end = week_range(args.minggu, args.zona)
        rows = asyncio.run(fetch_queue(database_url, start, end))
        prepare(args.minggu, rows, args.acak, args.sulit, args.paksa)
    elif args.command == 'gabung':
        merge(args.minggu)
    elif args.command == 'status':
        history = json.loads(HISTORY_PATH.read_text()) if HISTORY_PATH.exists() else {}
        write_summary(history)
        print(SUMMARY_PATH.read_text(encoding='utf-8'))
    else:
        export_real(args.keluar)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
