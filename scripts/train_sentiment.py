"""Script training, evaluasi hardening, verifikasi acceptance gate, dan ekspor artefak M6.

Contoh penggunaan:
    .venv/bin/python scripts/train_sentiment.py \\
        --version m6-v1.0.0 \\
        --out-dir artifacts/m6-v1.0.0 \\
        --check-gates
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score

# Pastikan root repo ada di sys.path saat dijalankan sebagai `python scripts/train_sentiment.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.sentiment.dataset import (  # noqa: E402
    ADVERSARIAL_TEST_SET,
    AMBIGUOUS_NEUTRAL_SAMPLES,
    BASELINE_TEST_SET,
    EXTREME_EDGE_INPUTS,
    generate_synthetic_corpus,
    load_real_dataset,
)
from app.sentiment.features import FEATURE_SCHEMA_VERSION, build_m6_pipeline  # noqa: E402
from app.sentiment.loader import current_sklearn_version, sha256_file  # noqa: E402
from app.sentiment.schemas import ModelManifest, NeutralBand  # noqa: E402
from app.sentiment.service import map_probability  # noqa: E402


def compute_ece(probs: np.ndarray, y_true: np.ndarray, bins: int = 10) -> float:
    conf = np.maximum(probs, 1.0 - probs)
    pred = (probs >= 0.5).astype(int)
    acc = (pred == y_true).astype(float)
    ece = 0.0
    for i in range(bins):
        lo = 0.5 + (i / bins) * 0.5
        hi = 0.5 + ((i + 1) / bins) * 0.5
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def evaluate_suite(model, suite: list[tuple[str, int, str]]) -> dict[str, float]:
    texts = [t for t, _, _ in suite]
    y_true = np.asarray([y for _, y, _ in suite], dtype=int)
    groups = np.asarray([g for _, _, g in suite])
    probs = model.predict_proba(texts)[:, 1]
    preds = (probs >= 0.5).astype(int)

    metrics = {
        'macro_f1': round(float(f1_score(y_true, preds, average='macro')), 4),
        'neg_precision': round(float(precision_score(y_true, preds, pos_label=0)), 4),
        'neg_recall': round(float(recall_score(y_true, preds, pos_label=0)), 4),
        'brier': round(float(brier_score_loss(y_true, probs)), 4),
        'ece': round(compute_ece(probs, y_true), 4),
    }
    hard_mask = groups == 'h'
    if hard_mask.any():
        metrics['f1_hard'] = round(
            float(f1_score(y_true[hard_mask], preds[hard_mask], average='macro')), 4
        )
    return metrics


def benchmark_latency(model) -> dict[str, float]:
    sample = 'Ayam bakarnya enak banget, tapi nunggunya agak lama sekitar 30 menit.'
    single_times: list[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        model.predict_proba([sample])
        single_times.append((time.perf_counter() - t0) * 1000)

    batch = [sample] * 100
    batch_times: list[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        model.predict_proba(batch)
        batch_times.append((time.perf_counter() - t0) * 1000)

    return {
        'single_p50_ms': round(float(np.percentile(single_times, 50)), 2),
        'single_p95_ms': round(float(np.percentile(single_times, 95)), 2),
        'batch100_p95_ms': round(float(np.percentile(batch_times, 95)), 2),
    }


def check_edge_inputs(model, band: NeutralBand, version: str) -> None:
    probs = model.predict_proba(EXTREME_EDGE_INPUTS)[:, 1]
    if np.isnan(probs).any():
        raise RuntimeError('Model menghasilkan NaN pada input ekstrem.')
    for p in probs:
        map_probability(float(p), low=band.low, high=band.high, model_version=version)


def evaluate_gates(
    baseline: dict[str, float],
    adversarial: dict[str, float],
    latency: dict[str, float],
    artifact_bytes: int,
) -> list[str]:
    failures: list[str] = []
    if baseline['macro_f1'] < 0.94:
        failures.append(f'baseline.macro_f1={baseline["macro_f1"]} < 0.94')
    if baseline.get('f1_hard', 0.0) < 0.88:
        failures.append(f'baseline.f1_hard={baseline.get("f1_hard")} < 0.88')
    if baseline['neg_recall'] < 0.90:
        failures.append(f'baseline.neg_recall={baseline["neg_recall"]} < 0.90')
    if adversarial['macro_f1'] < 0.85:
        failures.append(f'adversarial.macro_f1={adversarial["macro_f1"]} < 0.85')
    if adversarial['neg_recall'] < 0.88:
        failures.append(f'adversarial.neg_recall={adversarial["neg_recall"]} < 0.88')
    if baseline['brier'] > 0.05:
        failures.append(f'baseline.brier={baseline["brier"]} > 0.05')
    if baseline['ece'] > 0.08:
        failures.append(f'baseline.ece={baseline["ece"]} > 0.08')
    if latency['single_p95_ms'] >= 15.0:
        failures.append(f'latency.single_p95_ms={latency["single_p95_ms"]} >= 15.0')
    if latency['batch100_p95_ms'] >= 100.0:
        failures.append(f'latency.batch100_p95_ms={latency["batch100_p95_ms"]} >= 100.0')
    if artifact_bytes >= 5 * 1024 * 1024:
        failures.append(f'artifact_bytes={artifact_bytes} >= 5MB')
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description='Latih & evaluasi model sentimen M6 Hardened.')
    parser.add_argument('--version', default='m6-v1.0.0')
    parser.add_argument('--out-dir', type=Path, default=Path('artifacts/m6-v1.0.0'))
    parser.add_argument('--synthetic-size', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--real-data', type=Path, default=None)
    parser.add_argument('--real-weight', type=float, default=3.0)
    parser.add_argument('--c', type=float, default=2.0)
    parser.add_argument('--calibrated', action='store_true')
    parser.add_argument('--neutral-low', type=float, default=0.40)
    parser.add_argument('--neutral-high', type=float, default=0.60)
    parser.add_argument('--s3-prefix', default='sentiment/models')
    parser.add_argument('--check-gates', action='store_true')
    args = parser.parse_args()

    x_train, y_train = generate_synthetic_corpus(args.synthetic_size, seed=args.seed)
    weights = np.ones(len(y_train), dtype=float)

    if args.real_data is not None:
        x_real, y_real = load_real_dataset(args.real_data)
        x_train = x_train + x_real
        y_train = np.concatenate([y_train, y_real])
        weights = np.concatenate([weights, np.full(len(y_real), args.real_weight, dtype=float)])

    model = build_m6_pipeline(c=args.c, calibrated=args.calibrated)
    clf_step_name = model.steps[-1][0]
    model.fit(x_train, y_train, **{f'{clf_step_name}__sample_weight': weights})

    band = NeutralBand(low=args.neutral_low, high=args.neutral_high)
    baseline = evaluate_suite(model, BASELINE_TEST_SET)
    adversarial = evaluate_suite(model, ADVERSARIAL_TEST_SET)
    latency = benchmark_latency(model)
    check_edge_inputs(model, band, args.version)

    neutral_probs = model.predict_proba(AMBIGUOUS_NEUTRAL_SAMPLES)[:, 1]
    neutral_hits = sum(band.low <= float(p) <= band.high for p in neutral_probs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out_dir / 'model.joblib'
    joblib.dump(model, model_path, compress=3)
    artifact_bytes = model_path.stat().st_size
    digest = sha256_file(model_path)

    metrics = {
        'baseline_macro_f1': baseline['macro_f1'],
        'baseline_f1_hard': baseline.get('f1_hard', 0.0),
        'baseline_neg_recall': baseline['neg_recall'],
        'baseline_brier': baseline['brier'],
        'baseline_ece': baseline['ece'],
        'adversarial_macro_f1': adversarial['macro_f1'],
        'adversarial_neg_recall': adversarial['neg_recall'],
        'single_p95_ms': latency['single_p95_ms'],
        'batch100_p95_ms': latency['batch100_p95_ms'],
        'artifact_kb': round(artifact_bytes / 1024, 1),
        'neutral_sample_capture': round(neutral_hits / len(AMBIGUOUS_NEUTRAL_SAMPLES), 3),
    }

    manifest = ModelManifest(
        model_version=args.version,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        sklearn_version=current_sklearn_version(),
        model_key=f'{args.s3_prefix}/{args.version}/model.joblib',
        sha256=digest,
        neutral_band=band,
        trained_at=datetime.now(UTC).isoformat(),
        metrics=metrics,
    )
    manifest_path = args.out_dir / 'manifest.json'
    manifest_path.write_text(manifest.model_dump_json(indent=2) + '\n', encoding='utf-8')

    print(json.dumps({'version': args.version, 'metrics': metrics}, indent=2))

    failures = evaluate_gates(baseline, adversarial, latency, artifact_bytes)
    if failures:
        print('ACCEPTANCE GATE FAILED:', file=sys.stderr)
        for item in failures:
            print(f'  - {item}', file=sys.stderr)
        return 1 if args.check_gates else 0

    print('ALL ACCEPTANCE GATES PASSED.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
