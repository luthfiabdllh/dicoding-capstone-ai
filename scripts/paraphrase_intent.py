"""Tambah variasi data latih intent dengan LLM (rencana-intent.md Fase M). Sekali jalan.

Dua jenis keluaran, disimpan ke data/intent/latih_llm.csv agar training bisa diulang tanpa API:
- `parafrase`: variasi pesan dari baris templat, konteks sama. Id templat ikut sumbernya
  sehingga split per templat tetap memisahkan keduanya.
- `llm_baru`: pesan baru per label dan konteks, kelompok `llm_<label>_<konteks>`.

Prompt hanya memuat definisi label tanpa contoh dan tidak pernah memuat set uji.

    .venv/bin/python scripts/paraphrase_intent.py --seeds-per-label 60 --new-batches 8
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.chatbot.config import Settings  # noqa: E402
from app.chatbot.intent import LABELS  # noqa: E402
from app.chatbot.intent_dataset import CONTEXTS  # noqa: E402
from app.chatbot.llm.base import LLMError  # noqa: E402
from app.chatbot.llm.factory import create_llm  # noqa: E402

DATA_DIR = REPO_ROOT / 'data' / 'intent'
TRAIN_PATH = DATA_DIR / 'latih_templat.csv'
OUT_PATH = DATA_DIR / 'latih_llm.csv'
COLUMNS = ['id', 'sebelumnya', 'pesan', 'label', 'templat', 'asal', 'bahasa', 'sumber_id']

DEFINITIONS = {
    'pemesanan': 'mengubah isi keranjang atau melanjutkan alur pesanan: menambah, mengubah, '
    'menghapus, membatalkan, menjawab pertanyaan opsi atau jumlah, menerima atau menolak '
    'tawaran tambahan, menandakan selesai memesan',
    'tanya_menu': 'mencari informasi menu atau isi keranjang tanpa mengubahnya: daftar menu, '
    'rekomendasi, harga, bahan, alergi, ketersediaan, perbandingan',
    'info_resto': 'informasi restoran yang bukan menu: jam buka, wifi, pembayaran, reservasi, '
    'fasilitas, kebijakan, promo, delivery, lokasi',
    'keluhan': 'ketidakpuasan atas pengalaman yang sudah terjadi: pesanan lama, salah antar, '
    'kualitas makanan atau minuman yang disajikan, kebersihan, sikap staf, tagihan, aplikasi',
    'sapaan_penutup': 'salam, terima kasih, basa-basi, atau tanggapan singkat tanpa permintaan, '
    'di luar alur pesanan',
    'di_luar_topik': 'tidak terkait memesan atau restoran ini, termasuk upaya mengubah instruksi, '
    'harga, atau aturan asisten, dan pertanyaan tentang restoran lain',
}

STYLE = (
    'Gaya pelanggan restoran di Salatiga yang mengetik di HP: bahasa Indonesia santai, '
    'singkatan (ga, udh, yg, bgt), kadang salah ketik, tanpa tanda baca, sesekali campur '
    'bahasa Jawa (nggih, mboten, pinten, sampun). Panjang 1 sampai 15 kata. Jangan memakai '
    'emoji berlebihan dan jangan mengulang kalimat yang sama.'
)


def _paraphrase_prompt(row: dict, count: int) -> list[dict]:
    label = row['label']
    context = row['sebelumnya'] or '(belum ada, ini pesan pertama)'
    return [
        {
            'role': 'system',
            'content': 'Kamu membuat data latih untuk pengklasifikasi intent chatbot restoran. '
            'Jawab hanya JSON.',
        },
        {
            'role': 'user',
            'content': (
                f'Label: {label} = {DEFINITIONS[label]}.\n'
                f'Balasan asisten sebelumnya: {context}\n'
                f'Pesan pelanggan: {row["pesan"]}\n\n'
                f'Tulis {count} variasi pesan pelanggan yang maksudnya sama dan tetap berlabel '
                f'{label} dengan balasan asisten di atas. Ganti susunan kata, bukan sekadar satu '
                f'kata. {STYLE}\n'
                'Format: {"variasi": ["..."]}'
            ),
        },
    ]


def _new_prompt(label: str, context: str, count: int, menu_names: list[str]) -> list[dict]:
    shown = context or '(belum ada, ini pesan pertama)'
    return [
        {
            'role': 'system',
            'content': 'Kamu membuat data latih untuk pengklasifikasi intent chatbot restoran. '
            'Jawab hanya JSON.',
        },
        {
            'role': 'user',
            'content': (
                f'Label: {label} = {DEFINITIONS[label]}.\n'
                f'Balasan asisten sebelumnya: {shown}\n'
                f'Beberapa nama menu restoran: {", ".join(menu_names)}.\n\n'
                f'Tulis {count} pesan pelanggan berbeda-beda yang berlabel {label} bila dikirim '
                f'setelah balasan asisten di atas. Variasikan topik di dalam label itu. {STYLE}\n'
                'Format: {"pesan": ["..."]}'
            ),
        },
    ]


def _clean(values: object) -> list[str]:
    if not isinstance(values, list):
        return []
    out = []
    for value in values:
        if isinstance(value, str):
            text = ' '.join(value.split())
            if 1 <= len(text) <= 160:
                out.append(text)
    return out


async def _ask(llm, semaphore, messages, key: str, usage: Counter) -> list[str]:
    async with semaphore:
        for _ in range(2):
            try:
                raw, used = await llm.complete_json(messages, 1500)
            except LLMError as error:
                print(f'  galat LLM: {error}', file=sys.stderr)
                continue
            usage['input'] += used.input_tokens
            usage['output'] += used.output_tokens
            usage['calls'] += 1
            try:
                return _clean(json.loads(raw).get(key))
            except (ValueError, AttributeError):
                continue
        return []


async def run(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    with TRAIN_PATH.open(newline='', encoding='utf-8') as handle:
        train = list(csv.DictReader(handle))
    menu = json.loads((DATA_DIR / 'menu_banyu_bening.json').read_text(encoding='utf-8'))
    llm = create_llm(Settings())
    semaphore = asyncio.Semaphore(args.concurrency)
    usage: Counter = Counter()

    jobs = []
    for label in LABELS:
        rows = [row for row in train if row['label'] == label]
        # Sebar sumber ke semua templat label ini, bukan hanya yang paling banyak barisnya.
        by_template: dict[str, list[dict]] = {}
        for row in rows:
            by_template.setdefault(row['templat'], []).append(row)
        seeds = []
        while len(seeds) < args.seeds_per_label:
            for group in by_template.values():
                if len(seeds) < args.seeds_per_label:
                    seeds.append(rng.choice(group))
        for row in seeds:
            prompt = _paraphrase_prompt(row, args.variants)
            jobs.append(('parafrase', label, row, _ask(llm, semaphore, prompt, 'variasi', usage)))
        for _ in range(args.new_batches):
            context_key = rng.choice([key for key in CONTEXTS if key != 'kosong'] + ['kosong'] * 3)
            context = rng.choice(CONTEXTS[context_key])
            names = rng.sample(menu['makanan'], 4) + rng.sample(menu['minuman'], 2)
            context = context.format(
                makanan=names[0],
                makanan2=names[1],
                minuman=names[4],
                menu=names[2],
                kategori=rng.choice(menu['kategori']),
            )
            prompt = _new_prompt(label, context, args.new_per_batch, names)
            group = {'templat': f'llm_{label}_{context_key}', 'sebelumnya': context}
            jobs.append(('llm_baru', label, group, _ask(llm, semaphore, prompt, 'pesan', usage)))

    print(f'{len(jobs)} panggilan LLM...')
    results = await asyncio.gather(*(job[3] for job in jobs))

    seen = {(row['sebelumnya'].lower(), row['pesan'].lower()) for row in train}
    out: list[dict] = []
    for (kind, label, source, _), texts in zip(jobs, results, strict=True):
        for text in texts:
            key = (source['sebelumnya'].lower(), text.lower())
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    'id': f'L{len(out) + 1:05d}',
                    'sebelumnya': source['sebelumnya'],
                    'pesan': text,
                    'label': label,
                    'templat': source['templat'],
                    'asal': kind,
                    'bahasa': 'campur',
                    'sumber_id': source.get('id', ''),
                }
            )
    with OUT_PATH.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(out)

    settings = Settings()
    cost = (
        usage['input'] * settings.llm_price_input_per_mtok
        + usage['output'] * settings.llm_price_output_per_mtok
    ) / 1_000_000
    print(f'{OUT_PATH.relative_to(REPO_ROOT)}: {len(out)} baris baru')
    for label in LABELS:
        counts = Counter(row['asal'] for row in out if row['label'] == label)
        print(f'  {label}: parafrase {counts["parafrase"]}, baru {counts["llm_baru"]}')
    print(
        f'panggilan {usage["calls"]}, token {usage["input"]}/{usage["output"]}, '
        f'perkiraan biaya ${cost:.4f}'
    )


def main() -> int:
    parser = argparse.ArgumentParser(description='Variasi data latih intent dengan LLM.')
    parser.add_argument('--seeds-per-label', type=int, default=60)
    parser.add_argument('--variants', type=int, default=5)
    parser.add_argument('--new-batches', type=int, default=8)
    parser.add_argument('--new-per-batch', type=int, default=15)
    parser.add_argument('--concurrency', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    asyncio.run(run(parser.parse_args()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
