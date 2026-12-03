"""Latih model forecasting pemakaian bahan dan tulis artefak (`model.joblib` + `manifest.json`).

Fitur memakai `app.forecast.features` yang sama dengan layanan, sehingga tidak ada selisih
antara pelatihan dan inferensi. Dataset: Excel dengan sheet orders, order_items, recipes,
ingredients (format `Dataset_Dummy_Banyu_Bening`). pandas dan openpyxl hanya dibutuhkan skrip
ini, bukan layanan:

    uv run --with pandas --with openpyxl python scripts/train_forecast.py \\
        --dataset ../stock-forecasting/data/raw/dataset_banyu_bening.xlsx \\
        --out-dir artifacts/forecast-v1.0.0 --version forecast-v1.0.0 \\
        --safety-quantiles '{"rutin": 4.47, "jarang": 9.05, "sangat_jarang": 28.11}'

Kuantil safety stock berasal dari backtest mingguan (notebook riset), bukan dari skrip ini.
Hyperparameter bawaan = hasil tuning riset (Random Forest, max_depth=6, min_samples_leaf=20).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.artifacts import sha256_file  # noqa: E402
from app.forecast.features import (  # noqa: E402
    FEATURE_SCHEMA_VERSION,
    HORIZON_DAYS,
    MIN_HISTORY_DAYS,
    build_rows,
    complete_rows,
    day_dates,
    model_columns,
    prepare,
)
from app.forecast.schemas import ForecastManifest  # noqa: E402


def load_usage(dataset: Path):
    """Matriks pemakaian harian (bahan x hari) dari order `paid`, plus metadata bahan."""
    import pandas as pd

    sheets = pd.read_excel(dataset, sheet_name=['orders', 'order_items', 'recipes', 'ingredients'])
    orders = sheets['orders'].copy()
    orders['ordered_at'] = pd.to_datetime(orders['ordered_at'])
    paid = orders.loc[orders.payment_status == 'paid', ['order_id', 'ordered_at']].copy()
    paid['date'] = paid['ordered_at'].dt.normalize()
    lines = sheets['order_items'].merge(paid[['order_id', 'date']], on='order_id')
    usage = lines.merge(sheets['recipes'], on='menu_id')
    usage['use'] = usage['quantity'] * usage['qty_per_portion']
    matrix = usage.groupby(['ingredient_id', 'date'])['use'].sum().unstack(fill_value=0.0)
    days = pd.date_range(paid['date'].min(), paid['date'].max(), freq='D')
    ingredients = sheets['ingredients']
    matrix = matrix.reindex(columns=days, fill_value=0.0).reindex(
        ingredients['ingredient_id'], fill_value=0.0
    )
    return matrix.to_numpy(dtype=float), days[-1].date(), ingredients


def main() -> int:
    parser = argparse.ArgumentParser(description='Latih dan ekspor artefak model forecasting.')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--version', default='forecast-v1.0.0')
    parser.add_argument(
        '--safety-quantiles',
        required=True,
        help='JSON {"rutin": x, "jarang": y, "sangat_jarang": z}: persentil galat mingguan / skala',
    )
    parser.add_argument('--service-level', type=float, default=0.95)
    parser.add_argument('--max-depth', type=int, default=6)
    parser.add_argument('--min-samples-leaf', type=int, default=20)
    parser.add_argument('--n-estimators', type=int, default=300)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--metrics', default='{}', help='JSON metrik evaluasi riset untuk manifest')
    parser.add_argument('--notes', default='')
    args = parser.parse_args()

    quantiles = {key: float(value) for key, value in json.loads(args.safety_quantiles).items()}
    usage_history, last_day, ingredients = load_usage(args.dataset)
    history_len = usage_history.shape[1]
    usage = np.zeros((usage_history.shape[0], history_len + HORIZON_DAYS))
    usage[:, :history_len] = usage_history

    dates = day_dates(last_day, history_len, HORIZON_DAYS)
    prepared = prepare(usage, history_len)
    categories = ingredients['ingredient_category'].astype(str).tolist()
    units = ingredients['base_unit'].astype(str).tolist()
    shelf = ingredients['shelf_life_days'].astype(float).tolist()
    rows = complete_rows(
        build_rows(
            usage,
            dates,
            prepared,
            categories,
            units,
            shelf,
            np.arange(history_len),
            with_target=True,
        )
    )
    # Hanya kombinasi kategori/satuan dari bahan yang diramal yang menjadi kolom dummy.
    kept = np.flatnonzero(prepared.keep)
    columns = model_columns([categories[i] for i in kept], [units[i] for i in kept])
    from app.forecast.features import assemble

    matrix = assemble(rows, columns)
    model = RandomForestRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        n_jobs=-1,
        random_state=args.seed,
    )
    model.fit(matrix, rows.y_norm)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out_dir / 'model.joblib'
    joblib.dump(model, model_path)
    manifest = ForecastManifest(
        model_version=args.version,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        sklearn_version=sklearn.__version__,
        model_key='model.joblib',
        sha256=sha256_file(model_path),
        columns=columns,
        safety_quantiles=quantiles,
        service_level=args.service_level,
        min_history_days=MIN_HISTORY_DAYS,
        trained_at=datetime.now(UTC).isoformat(timespec='seconds'),
        metrics={key: float(value) for key, value in json.loads(args.metrics).items()},
        notes=args.notes,
    )
    (args.out_dir / 'manifest.json').write_text(
        manifest.model_dump_json(indent=2) + '\n', encoding='utf-8'
    )
    print(
        json.dumps(
            {
                'version': args.version,
                'rows': len(rows),
                'features': len(columns),
                'ingredients_modelled': int(prepared.keep.sum()),
                'history_days': history_len,
                'last_day': str(last_day),
                'sha256': manifest.sha256,
                'out_dir': str(args.out_dir),
            },
            indent=2,
        )
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
