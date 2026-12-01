"""Latih, evaluasi, dan ekspor model intent (rencana-intent.md Fase M).

Contoh:
    .venv/bin/python scripts/train_intent.py --version intent-v1.1.0 --check-gates \\
        --ds-model ../dicoding-capstone-ds/models/model_intent_classifier.joblib

Label set uji memakai `label_final` dari dua pelabel (scripts/intent_labeling.py) bila
pelabelan sudah selesai; selain itu `label_draf`.
Laporan menyebut sumber label yang dipakai.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import difflib
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.chatbot.intent import (  # noqa: E402
    DS_LABEL,
    INTENT_VERSION,
    LABELS,
    intents_from_tools,
)
from app.chatbot.intent_features import (  # noqa: E402
    FEATURE_SCHEMA_VERSION,
    MenuMasker,
    build_intent_pipeline,
    normalize,
)
from app.core.artifacts import sha256_file  # noqa: E402

DATA_DIR = REPO_ROOT / 'data' / 'intent'
TRAIN_FILES = [DATA_DIR / 'latih_templat.csv', DATA_DIR / 'latih_llm.csv']
TEST_PATH = DATA_DIR / 'uji.csv'
# Data latih memakai menu Banyu Bening; set uji memakai menu MOCK evals (dan kasus tambahan
# yang menyebut menu MOCK), sehingga penyamaran tiap sisi memakai katalognya sendiri.
TRAIN_MENU_PATH = DATA_DIR / 'menu_banyu_bening.json'
TEST_MENU_PATH = REPO_ROOT / 'evals' / 'fixtures' / 'context.mock.json'
C_GRID = [1.0, 4.0, 10.0]
MIN_COVERAGE = 0.5
THRESHOLDS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
NEAR_DUPLICATE_RATIO = 0.85


def _read(path: Path) -> list[dict]:
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def load_train() -> list[dict]:
    rows = []
    for path in TRAIN_FILES:
        if path.exists():
            rows.extend(_read(path))
    return rows


def load_test() -> tuple[list[dict], str]:
    """Label uji: `label_final` (sepakat atau hasil diskusi) bila dua pelabel sudah selesai.

    Selama perbedaan belum dibahas, baris tanpa `label_final` tidak dipakai. Sebelum pelabelan
    selesai, dipakai `label_draf` dan laporan menyebutnya.
    """
    rows = _read(TEST_PATH)
    labeled = [r for r in rows if r.get('label_pelabel_1') and r.get('label_pelabel_2')]
    if rows and len(labeled) == len(rows):
        final = [{**r, 'label': r['label_final']} for r in rows if r.get('label_final')]
        return final, f'label final dua pelabel tim DS ({len(final)}/{len(rows)} baris)'
    return [{**r, 'label': r['label_draf']} for r in rows], 'label draf (belum dilabeli tim DS)'


def drop_leaks(train: list[dict], test: list[dict]) -> tuple[list[dict], int]:
    """Buang baris latih yang sama atau hampir kembar dengan pesan uji.

    Kalimat umum pendek (<= 3 kata, mis. "iya", "halo") tidak dihitung bocor.
    """
    test_messages = [normalize(r['pesan']) for r in test]
    long_tests = [m for m in test_messages if len(m.split()) > 3]
    kept, dropped = [], 0
    for row in train:
        message = normalize(row['pesan'])
        if len(message.split()) > 3 and (
            message in long_tests
            or any(
                difflib.SequenceMatcher(None, message, other).ratio() >= NEAR_DUPLICATE_RATIO
                for other in long_tests
            )
        ):
            dropped += 1
            continue
        kept.append(row)
    return kept, dropped


def pairs(rows: list[dict]) -> list[tuple[str, str]]:
    return [(r['sebelumnya'], r['pesan']) for r in rows]


def maskers() -> tuple[MenuMasker, MenuMasker]:
    train_menu = json.loads(TRAIN_MENU_PATH.read_text(encoding='utf-8'))
    mock = json.loads(TEST_MENU_PATH.read_text(encoding='utf-8'))
    mock = mock.get('data', mock)
    test_names = [item['name'] for category in mock['categories'] for item in category['items']]
    return MenuMasker(train_menu['makanan'] + train_menu['minuman']), MenuMasker(test_names)


def ece(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(total)


def evaluate(y_true: list[str], proba: np.ndarray, classes: list[str]) -> dict:
    predicted = [classes[i] for i in proba.argmax(axis=1)]
    confidence = proba.max(axis=1)
    correct = np.array([p == t for p, t in zip(predicted, y_true, strict=True)])
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, predicted, labels=list(LABELS), zero_division=0
    )
    coverage = []
    for threshold in THRESHOLDS:
        mask = confidence >= threshold
        coverage.append(
            {
                'ambang': threshold,
                'cakupan': round(float(mask.mean()), 3),
                'akurasi': round(float(correct[mask].mean()), 3) if mask.any() else None,
            }
        )
    return {
        'akurasi': round(float(correct.mean()), 4),
        'macro_f1': round(float(f1_score(y_true, predicted, average='macro')), 4),
        'ece': round(ece(confidence, correct), 4),
        'per_kelas': {
            label: {
                'presisi': round(float(precision[i]), 3),
                'recall': round(float(recall[i]), 3),
                'f1': round(float(f1[i]), 3),
                'jumlah': int(support[i]),
            }
            for i, label in enumerate(LABELS)
        },
        'cakupan': coverage,
        'confusion': confusion_matrix(y_true, predicted, labels=list(LABELS)).tolist(),
        'prediksi': predicted,
        'keyakinan': confidence.round(3).tolist(),
    }


def choose_threshold(coverage: list[dict], target: float) -> float:
    """Ambang terendah yang akurasinya mencapai target pada data validasi, dengan cakupan
    minimal; bila tidak ada, ambang dengan akurasi tertinggi di antara yang cakupannya cukup."""
    enough = [row for row in coverage if row['cakupan'] >= MIN_COVERAGE and row['akurasi']]
    for row in enough:
        if row['akurasi'] >= target:
            return row['ambang']
    return max(enough, key=lambda row: row['akurasi'])['ambang'] if enough else 0.0


def ds_baseline(path: Path, test: list[dict]) -> dict:
    """Model Kode D (5 kelas, hanya pesan) pada set uji yang sama, dibandingkan di 5 kelas."""
    bundle = joblib.load(path)
    model, slang = bundle['model'], bundle.get('slang_map', {})
    texts = [' '.join(slang.get(w, w) for w in r['pesan'].lower().split()) for r in test]
    predicted = list(model.predict(texts))
    truth = [DS_LABEL[r['label']] for r in test]
    correct = sum(p == t for p, t in zip(predicted, truth, strict=True))
    return {
        'akurasi_5_kelas': round(correct / len(test), 4),
        'macro_f1_5_kelas': round(float(f1_score(truth, predicted, average='macro')), 4),
    }


async def llm_baseline(test: list[dict]) -> dict:
    """LLM zero-shot dengan definisi label, pada set uji yang sama."""
    from app.chatbot.config import Settings
    from app.chatbot.llm.factory import create_llm

    settings = Settings()
    llm = create_llm(settings)
    definitions = '\n'.join(f'- {label}' for label in LABELS)
    guide = (REPO_ROOT / 'docs' / 'intent' / 'pedoman-pelabelan.md').read_text(encoding='utf-8')
    label_table = guide.split('## Label', 1)[1].split('## Kasus ambigu', 1)[0]
    semaphore = asyncio.Semaphore(8)
    tokens = Counter()

    async def classify(row: dict) -> str:
        messages = [
            {
                'role': 'system',
                'content': 'Klasifikasikan pesan terakhir pelanggan chatbot restoran ke satu '
                f'label.\nLabel:\n{definitions}\n\nDefinisi dan prioritas:\n{label_table}\n'
                'Jawab JSON {"intent": "<label>"}.',
            },
            {
                'role': 'user',
                'content': f'ASISTEN: {row["sebelumnya"] or "(belum ada)"}\n'
                f'PELANGGAN: {row["pesan"]}',
            },
        ]
        async with semaphore:
            raw, usage = await llm.complete_json(messages, 800)
        tokens['input'] += usage.input_tokens
        tokens['output'] += usage.output_tokens
        try:
            label = json.loads(raw).get('intent')
        except ValueError:
            label = None
        return label if label in LABELS else 'tidak_valid'

    started = time.perf_counter()
    predicted = await asyncio.gather(*(classify(row) for row in test))
    elapsed = time.perf_counter() - started
    truth = [r['label'] for r in test]
    correct = sum(p == t for p, t in zip(predicted, truth, strict=True))
    keluhan = [p for p, t in zip(predicted, truth, strict=True) if t == 'keluhan']
    cost = (
        tokens['input'] * settings.llm_price_input_per_mtok
        + tokens['output'] * settings.llm_price_output_per_mtok
    ) / 1_000_000
    return {
        'model': llm.model,
        'akurasi': round(correct / len(test), 4),
        'macro_f1': round(
            float(f1_score(truth, predicted, labels=list(LABELS), average='macro')), 4
        ),
        'recall_keluhan': round(sum(p == 'keluhan' for p in keluhan) / max(len(keluhan), 1), 3),
        'jawaban_tidak_valid': sum(p == 'tidak_valid' for p in predicted),
        'biaya_per_1000_pesan_usd': round(cost / len(test) * 1000, 4),
        'detik_total': round(elapsed, 1),
        'prediksi': list(predicted),
    }


def load_real(path: Path, seed: int) -> tuple[list[dict], list[dict]]:
    """Pesan nyata berlabel (`intent_review.py ekspor`), dibagi per sesi 80/20 agar
    pesan dari sesi yang sama tidak ada di latih dan uji sekaligus."""
    rows = [
        {**row, 'asal': 'nyata', 'templat': f'nyata:{row["sesi"]}', 'bahasa': ''}
        for row in _read(path)
        if row['label'] in LABELS
    ]
    if len({row['sesi'] for row in rows}) < 5:
        return rows, []
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, test_idx = next(splitter.split(rows, groups=[row['sesi'] for row in rows]))
    return [rows[i] for i in train_idx], [rows[i] for i in test_idx]


def real_scores(model, x: list, y: list[str]) -> dict:
    predicted = np.array(model.predict(x))
    truth = np.array(y)
    keluhan = predicted[truth == 'keluhan']
    return {
        'akurasi': round(float((predicted == truth).mean()), 4),
        'macro_f1': round(
            float(f1_score(truth, predicted, labels=list(LABELS), average='macro')), 4
        ),
        'recall_keluhan': round(float((keluhan == 'keluhan').mean()), 3) if len(keluhan) else None,
    }


def tool_rule_labels(results_path: Path, test: list[dict]) -> list[str | None]:
    """Label aturan tool per baris uji dari transkrip hasil evals (id `E01.2` = skenario E01
    giliran 2). Baris tambahan tidak punya transkrip sehingga tidak berlabel aturan."""
    results = json.loads(results_path.read_text(encoding='utf-8'))
    tools = {
        f'{item["id"]}.{index}': turn.get('tools') or []
        for item in results['skenario']
        for index, turn in enumerate(item['transkrip'], start=1)
    }
    # Sama dengan produksi: tool pencarian (WEAK_TOOLS) tidak menentukan label.
    return [
        next(iter(intents_from_tools(tools[row['id']], strong_only=True)), None)
        if row['id'] in tools
        else None
        for row in test
    ]


def pipeline_scores(truth: np.ndarray, predicted: np.ndarray, **extra) -> dict:
    keluhan = predicted[truth == 'keluhan']
    return {
        'akurasi': round(float((predicted == truth).mean()), 4),
        'macro_f1': round(
            float(f1_score(truth, predicted, labels=list(LABELS), average='macro')), 4
        ),
        'recall_keluhan': round(float((keluhan == 'keluhan').mean()), 3),
        **extra,
    }


def latency_ms(model) -> float:
    sample = [('level pedasnya mau yang mana?', 'yang sedang aja kak')]
    times = []
    for _ in range(200):
        started = time.perf_counter()
        model.predict_proba(sample)
        times.append((time.perf_counter() - started) * 1000)
    return round(float(np.percentile(times, 95)), 2)


def dataset_sha256(rows: list[dict]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(f'{row["sebelumnya"]}\t{row["pesan"]}\t{row["label"]}\n'.encode())
    return digest.hexdigest()


def report_markdown(result: dict) -> str:
    test = result['uji']
    lines = [
        f'# Laporan model {result["versi"]}',
        '',
        f'- Data latih: {result["data"]["latih"]} baris ({result["data"]["latih_per_asal"]}), '
        f'{result["data"]["dibuang_bocor"]} baris dibuang karena mirip set uji',
        f'- Set uji: {result["data"]["uji"]} baris, label: {result["data"]["sumber_label_uji"]}',
        f'- Validasi (split per templat), C terpilih {result["c"]} dari {result["grid_c"]}: '
        f'akurasi {result["validasi"]["akurasi"]}, macro-F1 {result["validasi"]["macro_f1"]}, '
        f'ECE {result["validasi"]["ece"]}',
        f'- **Uji: akurasi {test["akurasi"]}, macro-F1 {test["macro_f1"]}, ECE {test["ece"]}**',
        f'- Ambang (dari validasi): {result["ambang"]}; pada uji cakupan '
        f'{result["uji_di_atas_ambang"]["cakupan"]}, akurasi '
        f'{result["uji_di_atas_ambang"]["akurasi"]}',
        f'- Latensi p95 satu pesan: {result["latensi_p95_ms"]} ms',
        '',
        '| Label | Presisi | Recall | F1 | Jumlah uji |',
        '|---|---|---|---|---|',
    ]
    for label, row in test['per_kelas'].items():
        lines.append(
            f'| {label} | {row["presisi"]} | {row["recall"]} | {row["f1"]} | {row["jumlah"]} |'
        )
    lines += ['', '| Ambang | Cakupan uji | Akurasi uji |', '|---|---|---|']
    for row in test['cakupan']:
        lines.append(f'| {row["ambang"]} | {row["cakupan"]} | {row["akurasi"]} |')
    lines += ['', 'Confusion matrix uji (baris = label benar, kolom = prediksi):', '']
    lines.append('| | ' + ' | '.join(LABELS) + ' |')
    lines.append('|---' * (len(LABELS) + 1) + '|')
    for label, row in zip(LABELS, test['confusion'], strict=True):
        lines.append(f'| {label} | ' + ' | '.join(str(v) for v in row) + ' |')
    if result.get('nyata'):
        real = result['nyata']
        lines += [
            '',
            '## Data nyata (Fase V)',
            '',
            f'- Latih nyata {real["latih_nyata"]} baris (bobot {real["bobot_nyata"]}), '
            f'uji nyata {real["uji_nyata"]} baris dari sesi yang tidak dilatih',
            f'- Gabungan sintetis + nyata: {json.dumps(real["gabungan"])}',
            f'- Sintetis saja: {json.dumps(real["sintetis_saja"])}',
        ]
    if result.get('pembanding'):
        lines += ['', '## Pembanding pada set uji yang sama', '']
        for name, values in result['pembanding'].items():
            lines.append(f'- {name}: {json.dumps(values, ensure_ascii=False)}')
    if result.get('gagal_gerbang'):
        lines += ['', '## Gerbang gagal', ''] + [f'- {item}' for item in result['gagal_gerbang']]
    lines += [
        '',
        '## Salah prediksi pada uji',
        '',
        '| id | sebelumnya | pesan | benar | prediksi | yakin |',
    ]
    lines.append('|---|---|---|---|---|---|')
    for row in result['salah']:
        previous = row['sebelumnya'][:50].replace('|', '/').replace('\n', ' ')
        lines.append(
            f'| {row["id"]} | {previous} | {row["pesan"]} | {row["label"]} | '
            f'{row["prediksi"]} | {row["yakin"]} |'
        )
    return '\n'.join(lines) + '\n'


def main() -> int:
    parser = argparse.ArgumentParser(description='Latih dan evaluasi model intent.')
    parser.add_argument('--version', default='intent-v1.1.0')
    parser.add_argument('--out-dir', type=Path, default=None)
    parser.add_argument('--target-accuracy', type=float, default=0.90)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--ds-model', type=Path, default=None)
    parser.add_argument('--llm-baseline', action='store_true', help='Panggil LLM (berbayar)')
    parser.add_argument('--s3-prefix', default='intent/models')
    parser.add_argument('--check-gates', action='store_true')
    parser.add_argument(
        '--nyata',
        type=Path,
        default=None,
        help='Pesan nyata berlabel dari `intent_review.py ekspor` (Fase V)',
    )
    parser.add_argument('--bobot-nyata', type=float, default=3.0)
    parser.add_argument(
        '--evals-results',
        type=Path,
        default=None,
        help='Hasil evals lengkap (JSON) untuk pembanding aturan tool per giliran',
    )
    args = parser.parse_args()
    out_dir = args.out_dir or REPO_ROOT / 'artifacts' / args.version

    test, test_label_source = load_test()
    train_all = load_train()
    real_train, real_test = load_real(args.nyata, args.seed) if args.nyata else ([], [])
    train, dropped = drop_leaks(train_all + real_train, test)
    train_masker, test_masker = maskers()
    x_train, y_train = train_masker.pairs(pairs(train)), [r['label'] for r in train]
    x_test = test_masker.pairs(pairs(test))
    groups = [r['templat'] for r in train]
    # Data nyata diberi bobot lebih tinggi dari data sintetis (rencana-intent.md Fase V).
    weights = np.array([args.bobot_nyata if r['asal'] == 'nyata' else 1.0 for r in train])

    # Validasi per templat: kalimat dari templat yang sama tidak ada di dua sisi. C dan ambang
    # dipilih di sini; set uji hanya dipakai sekali untuk melaporkan model akhir.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    fit_idx, val_idx = next(splitter.split(x_train, y_train, groups))
    grid = {}
    for c in C_GRID:
        candidate = build_intent_pipeline(c=c)
        candidate.fit(
            [x_train[i] for i in fit_idx],
            [y_train[i] for i in fit_idx],
            logisticregression__sample_weight=weights[fit_idx],
        )
        grid[c] = evaluate(
            [y_train[i] for i in val_idx],
            candidate.predict_proba([x_train[i] for i in val_idx]),
            list(candidate.classes_),
        )
    best_c = max(C_GRID, key=lambda c: (grid[c]['akurasi'], -grid[c]['ece']))
    validation = grid[best_c]
    threshold = choose_threshold(validation['cakupan'], args.target_accuracy)

    model = build_intent_pipeline(c=best_c)
    model.fit(x_train, y_train, logisticregression__sample_weight=weights)
    classes = list(model.classes_)
    real_result = None
    if real_test:
        # Uji nyata per sesi (tidak pernah dilatih), dibandingkan dengan model sintetis saja.
        x_real = train_masker.pairs(pairs(real_test))
        y_real = [r['label'] for r in real_test]
        synthetic = [i for i, r in enumerate(train) if r['asal'] != 'nyata']
        synthetic_model = build_intent_pipeline(c=best_c)
        synthetic_model.fit([x_train[i] for i in synthetic], [y_train[i] for i in synthetic])
        real_result = {
            'latih_nyata': sum(r['asal'] == 'nyata' for r in train),
            'uji_nyata': len(real_test),
            'bobot_nyata': args.bobot_nyata,
            'gabungan': real_scores(model, x_real, y_real),
            'sintetis_saja': real_scores(synthetic_model, x_real, y_real),
        }
    tested = evaluate([r['label'] for r in test], model.predict_proba(x_test), classes)
    confident = np.array(tested['keyakinan']) >= threshold
    truth = np.array([r['label'] for r in test])
    predicted = np.array(tested['prediksi'])
    above = {
        'cakupan': round(float(confident.mean()), 3),
        'akurasi': round(float((predicted[confident] == truth[confident]).mean()), 3)
        if confident.any()
        else None,
    }

    comparisons = {}
    if args.ds_model:
        comparisons['model Kode D (5 kelas, pesan saja)'] = ds_baseline(args.ds_model, test)
        ours = [DS_LABEL[p] for p in tested['prediksi']]
        ds_truth = [DS_LABEL[r['label']] for r in test]
        comparisons['model ini dipetakan ke 5 kelas'] = {
            'akurasi_5_kelas': round(
                sum(a == b for a, b in zip(ours, ds_truth, strict=True)) / len(test), 4
            ),
            'macro_f1_5_kelas': round(float(f1_score(ds_truth, ours, average='macro')), 4),
        }
    if args.llm_baseline:
        llm_result = asyncio.run(llm_baseline(test))
        llm_predicted = llm_result.pop('prediksi')
        comparisons['LLM zero-shot'] = llm_result
        # Alur produksi: model bila yakin >= ambang, selain itu LLM.
        hybrid = np.where(confident, predicted, np.array(llm_predicted))
        hybrid_keluhan = hybrid[truth == 'keluhan']
        comparisons['hibrida model + LLM'] = {
            'akurasi': round(float((hybrid == truth).mean()), 4),
            'macro_f1': round(
                float(f1_score(truth, hybrid, labels=list(LABELS), average='macro')), 4
            ),
            'recall_keluhan': round(float((hybrid_keluhan == 'keluhan').mean()), 3),
            'porsi_ke_llm': round(float(1 - confident.mean()), 3),
            'biaya_per_1000_pesan_usd': round(
                llm_result['biaya_per_1000_pesan_usd'] * float(1 - confident.mean()), 4
            ),
        }

    if args.evals_results:
        # Alur produksi: aturan tool dulu, lalu model (yakin), lalu LLM (bila diukur).
        rules = tool_rule_labels(args.evals_results, test)
        ruled = np.array([label is not None for label in rules])
        rule_labels = np.array([label or '' for label in rules])
        comparisons['(1) aturan tool saja'] = {
            'cakupan': round(float(ruled.mean()), 3),
            'akurasi_yang_berlabel': round(float((rule_labels[ruled] == truth[ruled]).mean()), 4)
            if ruled.any()
            else None,
        }
        rules_model = np.where(ruled, rule_labels, predicted)
        comparisons['aturan + model (tanpa LLM)'] = pipeline_scores(truth, rules_model)
        if args.llm_baseline:
            llm_labels = np.array(llm_predicted)
            comparisons['(3) aturan + LLM'] = pipeline_scores(
                truth,
                np.where(ruled, rule_labels, llm_labels),
                porsi_ke_llm=round(float(1 - ruled.mean()), 3),
            )
            to_llm = ~ruled & ~confident
            comparisons['(4) aturan + model + LLM'] = pipeline_scores(
                truth,
                np.where(ruled, rule_labels, np.where(confident, predicted, llm_labels)),
                porsi_ke_llm=round(float(to_llm.mean()), 3),
                biaya_per_1000_pesan_usd=round(
                    llm_result['biaya_per_1000_pesan_usd'] * float(to_llm.mean()), 4
                ),
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / 'model.joblib'
    joblib.dump(model, model_path, compress=3)
    p95 = latency_ms(model)
    keluhan_recall = tested['per_kelas']['keluhan']['recall']

    failures = []
    if above['akurasi'] is None or above['akurasi'] < 0.85:
        failures.append(f'akurasi uji di atas ambang {above["akurasi"]} < 0.85')
    if above['cakupan'] < MIN_COVERAGE:
        failures.append(f'cakupan uji di atas ambang {above["cakupan"]} < {MIN_COVERAGE}')
    if keluhan_recall < 0.90:
        failures.append(f'recall keluhan uji {keluhan_recall} < 0.90')
    if p95 >= 20:
        failures.append(f'latensi p95 {p95} ms >= 20 ms')

    wrong = [
        {**row, 'prediksi': p, 'yakin': c}
        for row, p, c in zip(test, tested['prediksi'], tested['keyakinan'], strict=True)
        if p != row['label']
    ]
    result = {
        'versi': args.version,
        'data': {
            'latih': len(train),
            'latih_per_asal': dict(Counter(r['asal'] for r in train)),
            'dibuang_bocor': dropped,
            'uji': len(test),
            'sumber_label_uji': test_label_source,
        },
        'validasi': {k: validation[k] for k in ('akurasi', 'macro_f1', 'ece', 'cakupan')},
        'grid_c': {str(c): {'akurasi': v['akurasi'], 'ece': v['ece']} for c, v in grid.items()},
        'c': best_c,
        'uji': {k: v for k, v in tested.items() if k not in ('prediksi', 'keyakinan')},
        'ambang': threshold,
        'uji_di_atas_ambang': above,
        'latensi_p95_ms': p95,
        'pembanding': comparisons,
        'nyata': real_result,
        'gagal_gerbang': failures,
        'salah': wrong,
    }
    manifest = {
        'model_version': args.version,
        'intent_version': INTENT_VERSION,
        'feature_schema_version': FEATURE_SCHEMA_VERSION,
        'sklearn_version': sklearn.__version__,
        'model_key': f'{args.s3_prefix}/{args.version}/model.joblib',
        'sha256': sha256_file(model_path),
        'labels': classes,
        'threshold': threshold,
        'dataset_sha256': dataset_sha256(train),
        'seed': args.seed,
        'c': best_c,
        'trained_at': datetime.now(UTC).isoformat(),
        'metrics': {
            'test_accuracy': tested['akurasi'],
            'test_macro_f1': tested['macro_f1'],
            'test_ece': tested['ece'],
            'test_accuracy_above_threshold': above['akurasi'],
            'test_coverage_above_threshold': above['cakupan'],
            'test_keluhan_recall': keluhan_recall,
            'validation_accuracy': validation['akurasi'],
            'latency_p95_ms': p95,
            'test_label_source': test_label_source,
            **(
                {
                    'real_test_accuracy': real_result['gabungan']['akurasi'],
                    'real_test_synthetic_only_accuracy': real_result['sintetis_saja']['akurasi'],
                    'real_train_rows': real_result['latih_nyata'],
                }
                if real_result
                else {}
            ),
        },
    }
    (out_dir / 'manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    (out_dir / 'laporan.md').write_text(report_markdown(result), encoding='utf-8')
    (out_dir / 'laporan.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )

    print(f'latih {len(train)} (dibuang bocor {dropped}), uji {len(test)} [{test_label_source}]')
    print(f'validasi (C={best_c}): akurasi {validation["akurasi"]}, ECE {validation["ece"]}')
    print(f'uji: akurasi {tested["akurasi"]}, macro-F1 {tested["macro_f1"]}, ECE {tested["ece"]}')
    print(f'ambang {threshold}: cakupan {above["cakupan"]}, akurasi {above["akurasi"]}')
    print(f'recall keluhan {keluhan_recall}, latensi p95 {p95} ms')
    for name, values in comparisons.items():
        print(f'{name}: {values}')
    if real_result:
        print(f'uji nyata: gabungan {real_result["gabungan"]}')
        print(f'uji nyata: sintetis saja {real_result["sintetis_saja"]}')
    print(f'laporan: {(out_dir / "laporan.md").relative_to(REPO_ROOT)}')
    if failures:
        print('GERBANG GAGAL:', *failures, sep='\n  - ', file=sys.stderr)
        return 1 if args.check_gates else 0
    print('SEMUA GERBANG LULUS.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
