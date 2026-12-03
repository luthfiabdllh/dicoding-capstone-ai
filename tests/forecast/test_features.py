"""Fitur forecasting: kebenaran nilai, kelompok bahan, dan tanpa kebocoran data."""

from __future__ import annotations

import numpy as np
import pytest

from app.forecast.features import (
    HORIZON_DAYS,
    LAGS,
    NUMERIC_FEATURES,
    build_rows,
    classify_group,
    complete_rows,
    day_dates,
    prepare,
)
from tests.forecast.conftest import AS_OF, HISTORY_DAYS, synthetic_usage


def _rows(usage, *, targets, with_target=False):
    history_len = HISTORY_DAYS
    full = np.zeros((usage.shape[0], history_len + HORIZON_DAYS))
    full[:, :history_len] = usage[:, :history_len]
    prepared = prepare(full, history_len)
    n = len(full)
    rows = build_rows(
        full,
        day_dates(AS_OF, history_len, HORIZON_DAYS),
        prepared,
        ['protein'] * n,
        ['gram'] * n,
        [3] * n,
        targets,
        with_target=with_target,
    )
    return rows, prepared


@pytest.mark.parametrize(
    ('zero_share', 'group'),
    [
        (0.0, 'rutin'),
        (0.4, 'rutin'),
        (0.41, 'jarang'),
        (0.9, 'jarang'),
        (0.91, 'sangat_jarang'),
        (0.9999, 'sangat_jarang'),
        (1.0, 'tanpa_riwayat'),
    ],
)
def test_group_boundaries(zero_share, group):
    assert classify_group(zero_share) == group


def test_synthetic_data_covers_every_group():
    prepared = prepare(np.pad(synthetic_usage(), ((0, 0), (0, HORIZON_DAYS))), HISTORY_DAYS)
    assert set(prepared.groups) == {'rutin', 'sangat_jarang', 'tanpa_riwayat'}
    assert not prepared.keep[-1]


def test_lag_and_rolling_values_match_definition():
    usage = synthetic_usage()
    target = HISTORY_DAYS  # hari pertama di luar riwayat
    rows, prepared = _rows(usage, targets=np.array([target]))
    mask = rows.ingredient == 0
    scale = prepared.scale[0]
    feature = {name: float(values[mask][0]) for name, values in rows.features.items()}
    for lag in LAGS:
        assert feature[f'lag_{lag}'] == pytest.approx(usage[0, target - lag] / scale)
    assert feature['roll_mean_7'] == pytest.approx(
        usage[0, target - 13 : target - 6].mean() / scale
    )
    assert feature['roll_mean_28'] == pytest.approx(
        usage[0, target - 34 : target - 6].mean() / scale
    )
    assert feature['exp_mean'] == pytest.approx(usage[0, : target - 6].mean() / scale)
    assert feature['roll_nz_28'] == pytest.approx((usage[0, target - 34 : target - 6] > 0).mean())
    assert feature['pooled_dow'] == pytest.approx(feature['exp_mean'] * feature['dow_factor'])


def test_features_ignore_values_after_history():
    # Kolom setelah riwayat adalah hari yang diramal: nilainya tidak boleh memengaruhi fitur.
    usage = synthetic_usage()
    targets = np.arange(HISTORY_DAYS, HISTORY_DAYS + HORIZON_DAYS)
    clean, _ = _rows(usage, targets=targets)
    dirty_usage = np.zeros((usage.shape[0], HISTORY_DAYS + HORIZON_DAYS))
    dirty_usage[:, :HISTORY_DAYS] = usage
    dirty_usage[:, HISTORY_DAYS:] = 1e9
    prepared = prepare(dirty_usage, HISTORY_DAYS)
    n = len(dirty_usage)
    dirty = build_rows(
        dirty_usage,
        day_dates(AS_OF, HISTORY_DAYS, HORIZON_DAYS),
        prepared,
        ['protein'] * n,
        ['gram'] * n,
        [3] * n,
        targets,
        with_target=False,
    )
    for name in NUMERIC_FEATURES:
        assert np.allclose(clean.features[name], dirty.features[name], equal_nan=True), name


def test_seven_day_horizon_uses_only_known_days():
    # Hari ke-7 ke depan memakai lag 7 = hari terakhir riwayat, bukan hari yang diramal.
    usage = synthetic_usage()
    last = HISTORY_DAYS + HORIZON_DAYS - 1
    rows, prepared = _rows(usage, targets=np.array([last]))
    mask = rows.ingredient == 0
    assert rows.features['lag_7'][mask][0] == pytest.approx(
        usage[0, HISTORY_DAYS - 1] / prepared.scale[0]
    )


def test_short_history_rows_are_dropped_for_training():
    usage = synthetic_usage()
    rows, _ = _rows(usage, targets=np.arange(HISTORY_DAYS), with_target=True)
    complete = complete_rows(rows)
    assert complete.target.min() == 34  # jendela 28 hari berakhir di t-7
    assert np.isfinite(complete.y_norm).all()
    assert len(complete) < len(rows)
