"""Data sintetis dan model kecil untuk tes modul forecast (tanpa dataset asli)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor

from app.forecast.config import ForecastSettings
from app.forecast.features import (
    FEATURE_SCHEMA_VERSION,
    HORIZON_DAYS,
    assemble,
    build_rows,
    complete_rows,
    day_dates,
    model_columns,
    prepare,
)
from app.forecast.loader import LoadedForecastModel
from app.forecast.schemas import ForecastManifest

TOKEN = 'forecast-token-' + 'x' * 32
AS_OF = date(2026, 10, 31)
HISTORY_DAYS = 100
CATEGORIES = ['protein', 'sayur_buah', 'bumbu_saus']
SHELF_LIFE = {'protein': 2, 'sayur_buah': 5, 'bumbu_saus': 365}
WEEKLY = np.array([0.8, 0.9, 0.85, 0.8, 1.25, 1.25, 1.15])
SAFETY = {'rutin': 4.0, 'jarang': 9.0, 'sangat_jarang': 28.0}


def synthetic_usage(n: int = 12, days: int = HISTORY_DAYS, seed: int = 0) -> np.ndarray:
    """n-2 bahan rutin, 1 bahan sangat jarang (2 hari terpakai), 1 bahan tanpa riwayat."""
    rng = np.random.default_rng(seed)
    weekday = np.array([d.weekday() for d in day_dates(AS_OF, days)])
    base = rng.uniform(20, 200, n)
    usage = rng.poisson(base[:, None] * WEEKLY[weekday][None, :]).astype(float)
    usage[n - 2] = 0.0
    usage[n - 2, [10, 60]] = 50.0
    usage[n - 1] = 0.0
    return usage


def ingredient_payload(index: int, usage_row, **overrides) -> dict:
    category = CATEGORIES[index % len(CATEGORIES)]
    payload = {
        'id': f'ING{index:03d}',
        'name': f'Bahan {index}',
        'category': category,
        'unit': 'gram',
        'shelfLifeDays': SHELF_LIFE[category],
        'minimumStock': 500,
        'unitCostIdr': 10,
        'currentStock': 0,
        'usage': [float(x) for x in usage_row],
    }
    return {**payload, **overrides}


def make_request(usage: np.ndarray | None = None, **overrides) -> dict:
    usage = synthetic_usage() if usage is None else usage
    body = {
        'tenantId': 'tenant-1',
        'asOfDate': AS_OF.isoformat(),
        'ingredients': [ingredient_payload(i, row) for i, row in enumerate(usage)],
    }
    return {**body, **overrides}


def train_tiny_model(usage: np.ndarray) -> tuple[RandomForestRegressor, list[str]]:
    history_len = usage.shape[1]
    full = np.zeros((usage.shape[0], history_len + HORIZON_DAYS))
    full[:, :history_len] = usage
    prepared = prepare(full, history_len)
    categories = [CATEGORIES[i % len(CATEGORIES)] for i in range(len(full))]
    units = ['gram'] * len(full)
    shelf = [SHELF_LIFE[c] for c in categories]
    rows = complete_rows(
        build_rows(
            full,
            day_dates(AS_OF, history_len, HORIZON_DAYS),
            prepared,
            categories,
            units,
            shelf,
            np.arange(history_len),
            with_target=True,
        )
    )
    kept = np.flatnonzero(prepared.keep)
    columns = model_columns([categories[i] for i in kept], ['gram'])
    model = RandomForestRegressor(n_estimators=20, max_depth=4, random_state=0)
    model.fit(assemble(rows, columns), rows.y_norm)
    return model, columns


def make_manifest(columns: list[str], **overrides) -> ForecastManifest:
    values = {
        'model_version': 'forecast-test',
        'feature_schema_version': FEATURE_SCHEMA_VERSION,
        'sklearn_version': '1.9.1',
        'sha256': 'a' * 64,
        'columns': columns,
        'safety_quantiles': SAFETY,
        'service_level': 0.95,
    }
    return ForecastManifest(**{**values, **overrides})


@pytest.fixture(scope='session')
def tiny_model() -> LoadedForecastModel:
    model, columns = train_tiny_model(synthetic_usage())
    return LoadedForecastModel(model, make_manifest(columns), 'test')


class ConstantModel:
    """Selalu meramal 1,0 (= tepat satu skala harian) agar saran stok bisa dihitung manual."""

    def predict(self, matrix):
        return np.ones(len(matrix))


@pytest.fixture
def constant_model() -> LoadedForecastModel:
    return LoadedForecastModel(ConstantModel(), make_manifest(['lag_7']), 'test')


@pytest.fixture
def settings() -> ForecastSettings:
    return ForecastSettings(_env_file=None, forecast_service_token=TOKEN)
