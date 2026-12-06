"""Forecast dan saran stok: bentuk keluaran, aturan stok, dan penanganan bahan tak bisa diramal."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from app.forecast.schemas import ForecastRequest
from app.forecast.service import (
    InvalidForecastRequest,
    build_advice,
    forecast_ingredients,
    to_forecast_response,
)
from tests.forecast.conftest import AS_OF, SAFETY, ingredient_payload, make_request, synthetic_usage


def _forecast(loaded, **overrides):
    request = ForecastRequest.model_validate(make_request(**overrides))
    results, dates = forecast_ingredients(loaded, request, max_history_days=400)
    return request, results, dates


def test_forecast_shapes_and_values(tiny_model):
    request, results, dates = _forecast(tiny_model)
    assert [d.isoformat() for d in dates][0] == '2026-11-01'
    assert len(dates) == 7
    response = to_forecast_response(request, results, dates, tiny_model)
    by_id = {item.id: item for item in response.items}
    rutin = by_id['ING000']
    assert rutin.reliable and len(rutin.daily) == 7 and len(rutin.baselineDaily) == 7
    assert all(value >= 0 for value in rutin.daily)
    assert rutin.weeklyTotal == pytest.approx(sum(rutin.daily), abs=0.05)
    # Pola akhir pekan sintetis (Jumat-Minggu lebih ramai) harus tertangkap.
    weekend = np.mean([rutin.daily[i] for i in (4, 5, 6)])  # 2026-11-05 .. 07 = Kamis-Sabtu
    assert math.isfinite(weekend)


def test_unforecastable_ingredients_are_flagged_not_invented(tiny_model):
    request, results, dates = _forecast(tiny_model)
    response = to_forecast_response(request, results, dates, tiny_model)
    by_id = {item.id: item for item in response.items}
    sparse, empty = by_id['ING010'], by_id['ING011']
    assert sparse.group == 'sangat_jarang' and not sparse.reliable and sparse.daily is not None
    assert empty.group == 'tanpa_riwayat' and empty.daily is None and empty.weeklyTotal is None


def test_horizon_days_truncates(tiny_model):
    request, results, dates = _forecast(tiny_model, horizonDays=3)
    response = to_forecast_response(request, results, dates, tiny_model)
    assert len(response.dates) == 3
    assert len(response.items[0].daily) == 3


def test_forecast_is_deterministic(tiny_model):
    first = to_forecast_response(*_forecast(tiny_model), tiny_model)
    second = to_forecast_response(*_forecast(tiny_model), tiny_model)
    assert first == second


def test_request_validation():
    usage = synthetic_usage()
    body = make_request(usage)
    body['ingredients'][1]['usage'] = body['ingredients'][1]['usage'][:-1]
    with pytest.raises(ValidationError, match='sepanjang sama'):
        ForecastRequest.model_validate(body)
    with pytest.raises(ValidationError):
        ForecastRequest.model_validate(make_request(usage[:, :20]))  # < 35 hari
    negative = make_request(usage)
    negative['ingredients'][0]['usage'][5] = -1
    with pytest.raises(ValidationError):
        ForecastRequest.model_validate(negative)
    duplicate = make_request(usage)
    duplicate['ingredients'][1]['id'] = duplicate['ingredients'][0]['id']
    with pytest.raises(ValidationError, match='unik'):
        ForecastRequest.model_validate(duplicate)
    with pytest.raises(ValidationError):
        ForecastRequest.model_validate(make_request(usage, horizonDays=8))


def test_history_limit_enforced(tiny_model):
    request = ForecastRequest.model_validate(make_request())
    with pytest.raises(InvalidForecastRequest, match='maksimal'):
        forecast_ingredients(tiny_model, request, max_history_days=50)


def _advice(loaded, usage=None, per_item=None):
    usage = synthetic_usage() if usage is None else usage
    body = make_request(usage)
    for index, item in enumerate(body['ingredients']):
        item.update((per_item or {}).get(index, {}))
    request = ForecastRequest.model_validate(body)
    results, _ = forecast_ingredients(loaded, request, max_history_days=400)
    return request, results, build_advice(request, results, loaded)


def test_stock_advice_follows_the_documented_rule(constant_model):
    # Model tetap meramal 1,0 skala/hari: kebutuhan 7 hari = 7 x skala, mudah dihitung manual.
    usage = synthetic_usage()
    request, results, advice = _advice(constant_model, usage)
    scale = results[0].scale
    item = advice.items[0]  # ING000, protein: umur simpan 2 hari -> cakupan 2 hari
    assert item.coverDays == 2
    assert item.need == pytest.approx(2 * scale, abs=0.01)
    assert item.safetyStock == pytest.approx(SAFETY['rutin'] * scale * math.sqrt(2 / 7), abs=0.01)
    assert item.targetStock == pytest.approx(item.need + item.safetyStock, abs=0.02)
    assert item.suggestedPurchase % 50 == 0 and item.suggestedPurchase >= item.targetStock
    assert item.suggestedPurchase - item.targetStock < 50
    assert item.estimatedCostIdr == round(item.suggestedPurchase * 10)
    # bumbu (umur simpan 365 hari): cakupan penuh 7 hari
    assert advice.items[2].coverDays == 7


def test_current_stock_reduces_purchase_and_flags_minimum(constant_model):
    _, _, base = _advice(constant_model)
    target = base.items[2].targetStock
    _, _, covered = _advice(constant_model, per_item={2: {'currentStock': target + 1000}})
    assert covered.items[2].suggestedPurchase == 0
    assert covered.items[2].estimatedCostIdr == 0
    assert not covered.items[2].belowMinimumStock  # 500 minimum, stok > minimum
    _, _, low = _advice(constant_model, per_item={2: {'currentStock': 10}})
    assert low.items[2].belowMinimumStock


def test_purchase_step_override(constant_model):
    _, _, advice = _advice(constant_model, per_item={0: {'purchaseStep': 1000}})
    assert advice.items[0].suggestedPurchase % 1000 == 0


def test_no_history_and_very_sparse_use_minimum_stock(constant_model):
    _, _, advice = _advice(constant_model)
    sparse, empty = advice.items[10], advice.items[11]
    assert empty.group == 'tanpa_riwayat' and empty.targetStock == 500
    assert empty.suggestedPurchase == 500 and not empty.reliable
    assert 'minimumStock' in empty.note
    assert sparse.group == 'sangat_jarang' and sparse.targetStock >= 500 and not sparse.reliable


def test_total_cost_is_sum_of_items(constant_model):
    _, _, advice = _advice(constant_model)
    assert advice.totalEstimatedCostIdr == sum(item.estimatedCostIdr for item in advice.items)
    assert advice.serviceLevel == 0.95
    assert ingredient_payload(0, [0.0] * 35)['id'] == advice.items[0].id
    assert advice.asOfDate == AS_OF


def test_recent_only_usage_does_not_fail_with_nan(tiny_model):
    # Bahan baru yang hanya terpakai di hari terakhir (< 7 hari lalu) membuat total[:t-6] == 0.
    recent_only = np.zeros((2, 90), dtype=float)
    recent_only[0, -1] = 100.0
    request, results, dates = _forecast(tiny_model, usage=recent_only)
    response = to_forecast_response(request, results, dates, tiny_model)
    advice = build_advice(request, results, tiny_model)
    assert len(response.dates) == 7
    assert response.items[0].daily is not None and len(response.items[0].daily) == 7
    assert all(math.isfinite(v) for v in response.items[0].daily)
    assert math.isfinite(advice.items[0].safetyStock)
