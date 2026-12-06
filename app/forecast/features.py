"""Fitur forecasting pemakaian bahan harian (NumPy murni).

Dipakai bersama oleh skrip pelatihan (`scripts/train_forecast.py`) dan layanan inferensi,
supaya fitur saat melatih dan saat melayani identik. Semua fitur riwayat hanya memakai data
yang berumur >= 7 hari terhadap hari target, jadi satu model meramal hari mana pun dalam 7 hari
ke depan tanpa forecast rekursif dan tanpa kebocoran data. Target dan fitur riwayat dibagi
skala bahan (rata-rata pemakaian harian di riwayat) agar satu model global tidak didominasi
bahan bervolume besar.

Ubah modul ini hanya bersama versi skema fitur (`FEATURE_SCHEMA_VERSION`) dan artefak baru.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

FEATURE_SCHEMA_VERSION = 'forecast-v1'
HORIZON_DAYS = 7
LAGS = (7, 14, 21, 28)
# Fitur terpanjang memakai jendela 28 hari yang berakhir di t-7 (t-34): hari target pertama
# di luar riwayat butuh riwayat minimal 35 hari.
MIN_HISTORY_DAYS = 35
NO_HISTORY = 'tanpa_riwayat'
FORECAST_GROUPS = ('rutin', 'jarang', 'sangat_jarang')

NUMERIC_FEATURES = [
    'lag_7',
    'lag_14',
    'lag_21',
    'lag_28',
    'roll_mean_7',
    'roll_mean_14',
    'roll_mean_28',
    'roll_nz_28',
    'is_fri_sun',
    'day_of_month',
    'is_month_end',
    'log_scale',
    'log_shelf_life',
    'exp_mean',
    'dow_factor',
    'g_lag_7',
    'g_roll_28',
    'pooled_dow',
    'roll28_dow',
]


def classify_group(zero_share: float) -> str:
    """Kelompok bahan dari proporsi hari tanpa pemakaian di riwayat."""
    if zero_share <= 0.4:
        return 'rutin'
    if zero_share <= 0.9:
        return 'jarang'
    if zero_share <= 0.9999:
        return 'sangat_jarang'
    return NO_HISTORY


@dataclass(frozen=True)
class Prepared:
    scale: np.ndarray  # (n,) rata-rata pemakaian harian di riwayat
    zero_share: np.ndarray
    groups: list[str]
    keep: np.ndarray  # (n,) bool: bahan yang diramal (punya riwayat pemakaian)
    total: np.ndarray  # (L,) permintaan total ternormalisasi semua bahan yang diramal


def prepare(usage: np.ndarray, history_len: int) -> Prepared:
    """`usage` (n, L): riwayat di kolom [0, history_len); sisanya hari ke depan (diabaikan)."""
    history = usage[:, :history_len]
    scale = history.mean(axis=1)
    zero_share = (history == 0).mean(axis=1)
    groups = [classify_group(float(z)) for z in zero_share]
    keep = np.array([g != NO_HISTORY and s > 0 for g, s in zip(groups, scale, strict=True)])
    total = np.zeros(usage.shape[1])
    if keep.any():
        total = (usage[keep] / scale[keep, None]).sum(axis=0)
    return Prepared(scale, zero_share, groups, keep, total)


def _window_mean(cumulative: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Rata-rata jendela [start, end] (inklusif) dari jumlah kumulatif berawalan 0.

    Bernilai NaN bila jendela mulai sebelum hari pertama (riwayat belum cukup).
    """
    out = np.full(len(start), np.nan)
    ok = start >= 0
    out[ok] = (cumulative[end[ok] + 1] - cumulative[start[ok]]) / (end[ok] - start[ok] + 1)
    return out


def _market_features(total: np.ndarray) -> dict[str, np.ndarray]:
    """Faktor hari dan sinyal permintaan total (hanya dari data berumur >= 7 hari)."""
    length = len(total)
    t = np.arange(length)
    same_dow = np.full(length, np.nan)
    sums, counts = np.zeros(7), np.zeros(7)
    for index in range(length):
        residue = index % 7  # tanggal berurutan: hari-dalam-minggu sama = sisa bagi 7 sama
        if counts[residue] > 0:
            same_dow[index] = sums[residue] / counts[residue]
        sums[residue] += total[index]
        counts[residue] += 1

    cumulative = np.concatenate([[0.0], np.cumsum(total)])
    end = t - 7
    overall = np.full(length, np.nan)
    ok = end >= 6  # minimal 7 pengamatan
    overall[ok] = cumulative[end[ok] + 1] / (end[ok] + 1)
    roll_28 = _window_mean(cumulative, t - 34, end)

    dow_factor = np.full(length, np.nan)
    g_lag_7 = np.full(length, np.nan)
    g_roll_28 = np.full(length, np.nan)

    pos = ok & (overall > 0)
    zero_base = ok & (overall == 0) & np.isfinite(roll_28) & np.isfinite(same_dow)
    dow_factor[pos] = same_dow[pos] / overall[pos]
    g_lag_7[pos] = total[end[pos]] / overall[pos]
    g_roll_28[pos] = roll_28[pos] / overall[pos]

    dow_factor[zero_base] = 1.0
    g_lag_7[zero_base] = 0.0
    g_roll_28[zero_base] = 0.0
    return {
        'dow_factor': dow_factor,
        'g_lag_7': g_lag_7,
        'g_roll_28': g_roll_28,
    }


@dataclass
class FeatureRows:
    ingredient: np.ndarray  # (rows,) indeks bahan pada input
    target: np.ndarray  # (rows,) indeks hari target
    features: dict[str, np.ndarray]
    scale: np.ndarray  # (rows,)
    dow: np.ndarray  # (rows,) hari dalam minggu, Senin = 0
    y_norm: np.ndarray | None  # (rows,) pemakaian aktual / skala (hanya untuk pelatihan)
    categories: list[str]
    units: list[str]

    def __len__(self) -> int:
        return len(self.target)


def build_rows(
    usage: np.ndarray,
    dates: Sequence[date],
    prepared: Prepared,
    categories: Sequence[str],
    units: Sequence[str],
    shelf_life_days: Sequence[float],
    targets: np.ndarray,
    *,
    with_target: bool,
) -> FeatureRows:
    """Baris fitur untuk setiap bahan yang diramal pada setiap indeks hari di `targets`."""
    market = _market_features(prepared.total)
    weekday = np.array([d.weekday() for d in dates])
    day_of_month = np.array([d.day for d in dates])
    chunks: dict[str, list[np.ndarray]] = {name: [] for name in NUMERIC_FEATURES}
    ingredient_ids, target_ids, scales, ys = [], [], [], []

    for i in np.flatnonzero(prepared.keep):
        y = usage[i]
        scale = float(prepared.scale[i])
        cumulative = np.concatenate([[0.0], np.cumsum(y)])
        nonzero = np.concatenate([[0.0], np.cumsum(y > 0)])
        end = targets - 7
        features: dict[str, np.ndarray] = {}
        for lag in LAGS:
            index = targets - lag
            features[f'lag_{lag}'] = np.where(
                index >= 0, y[np.clip(index, 0, None)] / scale, np.nan
            )
        for window in (7, 14, 28):
            mean = _window_mean(cumulative, targets - 7 - (window - 1), end)
            features[f'roll_mean_{window}'] = mean / scale
        features['roll_nz_28'] = _window_mean(nonzero, targets - 34, end)
        exp_mean = np.full(len(targets), np.nan)
        ok = end >= 6
        exp_mean[ok] = cumulative[end[ok] + 1] / (end[ok] + 1) / scale
        features['exp_mean'] = exp_mean
        features['is_fri_sun'] = np.isin(weekday[targets], (4, 5, 6)).astype(float)
        features['day_of_month'] = day_of_month[targets].astype(float)
        features['is_month_end'] = (day_of_month[targets] >= 25).astype(float)
        features['log_scale'] = np.full(len(targets), math.log1p(scale))
        features['log_shelf_life'] = np.full(len(targets), math.log1p(float(shelf_life_days[i])))
        for name, series in market.items():
            features[name] = series[targets]
        features['pooled_dow'] = features['exp_mean'] * features['dow_factor']
        features['roll28_dow'] = features['roll_mean_28'] * features['dow_factor']

        for name in NUMERIC_FEATURES:
            chunks[name].append(features[name])
        ingredient_ids.append(np.full(len(targets), i))
        target_ids.append(targets)
        scales.append(np.full(len(targets), scale))
        if with_target:
            ys.append(y[targets] / scale)

    if not ingredient_ids:
        empty = np.array([], dtype=float)
        return FeatureRows(
            empty.astype(int),
            empty.astype(int),
            {name: empty for name in NUMERIC_FEATURES},
            empty,
            empty.astype(int),
            empty if with_target else None,
            list(categories),
            list(units),
        )

    target_all = np.concatenate(target_ids)
    return FeatureRows(
        ingredient=np.concatenate(ingredient_ids),
        target=target_all,
        features={name: np.concatenate(values) for name, values in chunks.items()},
        scale=np.concatenate(scales),
        dow=weekday[target_all],
        y_norm=np.concatenate(ys) if with_target else None,
        categories=list(categories),
        units=list(units),
    )


def complete_rows(rows: FeatureRows) -> FeatureRows:
    """Buang baris dengan fitur belum lengkap (riwayat awal yang terlalu pendek)."""
    mask = np.ones(len(rows), dtype=bool)
    for values in rows.features.values():
        mask &= np.isfinite(values)
    return FeatureRows(
        rows.ingredient[mask],
        rows.target[mask],
        {name: values[mask] for name, values in rows.features.items()},
        rows.scale[mask],
        rows.dow[mask],
        rows.y_norm[mask] if rows.y_norm is not None else None,
        rows.categories,
        rows.units,
    )


def model_columns(categories: Sequence[str], units: Sequence[str]) -> list[str]:
    """Urutan kolom matriks fitur saat pelatihan: numerik, hari, kategori, satuan."""
    return [
        *NUMERIC_FEATURES,
        *[f'dow_{day}' for day in range(7)],
        *[f'cat_{name}' for name in sorted(set(categories))],
        *[f'unit_{name}' for name in sorted(set(units))],
    ]


def assemble(rows: FeatureRows, columns: Sequence[str]) -> np.ndarray:
    """Matriks fitur sesuai `columns` artefak; kategori/satuan yang tak dikenal menjadi nol."""
    matrix = np.zeros((len(rows), len(columns)))
    categories = np.array([rows.categories[i] for i in rows.ingredient], dtype=object)
    units = np.array([rows.units[i] for i in rows.ingredient], dtype=object)
    for position, name in enumerate(columns):
        if name in rows.features:
            matrix[:, position] = rows.features[name]
        elif name.startswith('dow_'):
            matrix[:, position] = rows.dow == int(name[4:])
        elif name.startswith('cat_'):
            matrix[:, position] = categories == name[4:]
        elif name.startswith('unit_'):
            matrix[:, position] = units == name[5:]
    return matrix


def day_dates(as_of: date, history_len: int, extra: int = 0) -> list[date]:
    """Tanggal berurutan: `history_len` hari berakhir di `as_of`, lalu `extra` hari berikutnya."""
    start = as_of - timedelta(days=history_len - 1)
    return [start + timedelta(days=offset) for offset in range(history_len + extra)]
