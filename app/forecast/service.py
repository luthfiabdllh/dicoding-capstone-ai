"""Runtime forecasting: lifecycle model, inferensi non-blocking, dan saran stok.

Forecast: model ML global (Random Forest) pada fitur `app.forecast.features`. Saran stok:
kebutuhan selama hari cakupan + safety stock dari galat peramalan mingguan hasil backtest.
Bahan tanpa riwayat atau sangat jarang dipakai tidak bisa diramal dan memakai `minimumStock`.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from dataclasses import dataclass
from datetime import date

import anyio
import numpy as np

from app.core.logging import configure_json_logger
from app.forecast.config import ForecastSettings
from app.forecast.features import (
    HORIZON_DAYS,
    NO_HISTORY,
    FeatureRows,
    assemble,
    build_rows,
    complete_rows,
    day_dates,
    prepare,
)
from app.forecast.loader import ArtifactError, ArtifactLoader, LoadedForecastModel
from app.forecast.schemas import (
    ForecastHealth,
    ForecastRequest,
    ForecastResponse,
    IngredientForecast,
    IngredientInput,
    StockAdviceItem,
    StockAdviceResponse,
)

logger = configure_json_logger('forecast')

# Kelipatan pembelian bawaan per satuan bila Nest tidak mengirim `purchaseStep` (asumsi).
DEFAULT_PURCHASE_STEP = {'gram': 50.0, 'ml': 50.0, 'pcs': 1.0}


class ModelUnavailableError(Exception):
    """Dilempar saat model belum siap atau dinonaktifkan."""


class InvalidForecastRequest(Exception):
    """Permintaan valid secara skema tetapi tidak dapat diproses."""


@dataclass
class _Result:
    group: str
    scale: float
    reliable: bool
    daily: np.ndarray | None
    baseline: np.ndarray | None


def forecast_ingredients(
    loaded: LoadedForecastModel, request: ForecastRequest, *, max_history_days: int
) -> tuple[list[_Result], list[date]]:
    """Forecast `horizonDays` hari untuk semua bahan; satuan sama dengan satuan `usage`."""
    ingredients = request.ingredients
    history_len = len(ingredients[0].usage)
    if history_len > max_history_days:
        raise InvalidForecastRequest(f'Riwayat maksimal {max_history_days} hari.')
    if history_len < loaded.manifest.min_history_days:
        raise InvalidForecastRequest(
            f'Riwayat minimal {loaded.manifest.min_history_days} hari per bahan.'
        )
    horizon = request.horizonDays
    usage = np.zeros((len(ingredients), history_len + HORIZON_DAYS))
    for index, item in enumerate(ingredients):
        usage[index, :history_len] = item.usage
    dates = day_dates(request.asOfDate, history_len, HORIZON_DAYS)
    prepared = prepare(usage, history_len)
    targets = np.arange(history_len, history_len + HORIZON_DAYS)
    rows = build_rows(
        usage,
        dates,
        prepared,
        [item.category for item in ingredients],
        [item.unit for item in ingredients],
        [item.shelfLifeDays for item in ingredients],
        targets,
        with_target=False,
    )
    predictions = _predict_rows(loaded, rows)

    results: list[_Result] = []
    for index in range(len(ingredients)):
        group = prepared.groups[index]
        scale = float(prepared.scale[index])
        if not prepared.keep[index]:
            results.append(_Result(group, scale, False, None, None))
            continue
        mask = rows.ingredient == index
        results.append(
            _Result(
                group=group,
                scale=scale,
                reliable=group != 'sangat_jarang',
                daily=predictions['model'][mask][:horizon],
                baseline=predictions['baseline'][mask][:horizon],
            )
        )
    return results, dates[history_len : history_len + horizon]


def _predict_rows(loaded: LoadedForecastModel, rows: FeatureRows) -> dict[str, np.ndarray]:
    complete = complete_rows(rows)
    if len(complete) != len(rows):
        raise InvalidForecastRequest('Riwayat terlalu pendek untuk membentuk fitur.')
    if len(rows) == 0:
        empty = np.array([])
        return {'model': empty, 'baseline': empty}
    matrix = assemble(rows, loaded.manifest.columns)
    normalized = np.clip(np.asarray(loaded.model.predict(matrix), dtype=float), 0.0, None)
    baseline = np.clip(rows.features['pooled_dow'], 0.0, None)
    return {'model': normalized * rows.scale, 'baseline': baseline * rows.scale}


def _round(values: np.ndarray, digits: int = 2) -> list[float]:
    return [round(float(value), digits) for value in values]


def to_forecast_response(
    request: ForecastRequest, results: list[_Result], dates: list[date], loaded: LoadedForecastModel
) -> ForecastResponse:
    items = []
    for ingredient, result in zip(request.ingredients, results, strict=True):
        note = ''
        if result.group == NO_HISTORY:
            note = 'tanpa riwayat pemakaian: tidak diramal'
        elif not result.reliable:
            note = 'sangat jarang dipakai: forecast tidak andal'
        items.append(
            IngredientForecast(
                id=ingredient.id,
                group=result.group,
                reliable=result.reliable,
                daily=None if result.daily is None else _round(result.daily),
                weeklyTotal=None if result.daily is None else round(float(result.daily.sum()), 2),
                baselineDaily=None if result.baseline is None else _round(result.baseline),
                note=note,
            )
        )
    return ForecastResponse(
        asOfDate=request.asOfDate,
        dates=dates,
        horizonDays=request.horizonDays,
        items=items,
        modelVersion=loaded.manifest.model_version,
        serviceLevel=loaded.manifest.service_level,
    )


def _purchase_step(item: IngredientInput) -> float:
    return item.purchaseStep or DEFAULT_PURCHASE_STEP.get(item.unit.lower(), 1.0)


def build_advice(
    request: ForecastRequest, results: list[_Result], loaded: LoadedForecastModel
) -> StockAdviceResponse:
    quantiles = loaded.manifest.safety_quantiles
    items: list[StockAdviceItem] = []
    for ingredient, result in zip(request.ingredients, results, strict=True):
        shelf = ingredient.shelfLifeDays
        cover = int(min(HORIZON_DAYS, max(shelf, 1)))
        current = float(ingredient.currentStock or 0.0)
        need = safety = 0.0
        note = ''
        if result.daily is None:
            target = ingredient.minimumStock
            note = 'tanpa riwayat pemakaian: memakai minimumStock'
        else:
            need = float(result.daily[:cover].sum())
            safety = float(quantiles.get(result.group, 0.0)) * result.scale * math.sqrt(cover / 7)
            target = need + safety
            if result.group == 'sangat_jarang':
                target = max(target, ingredient.minimumStock)
                note = 'forecast tidak andal (sangat jarang): lantai minimumStock'
            elif cover < HORIZON_DAYS:
                note = f'cakupan dibatasi umur simpan ({shelf} hari)'
        step = _purchase_step(ingredient)
        shortfall = max(0.0, target - current)
        purchase = math.ceil(shortfall / step) * step if shortfall > 0 else 0.0
        items.append(
            StockAdviceItem(
                id=ingredient.id,
                name=ingredient.name,
                group=result.group,
                shelfLifeDays=shelf,
                coverDays=cover,
                need=round(need, 2),
                safetyStock=round(safety, 2),
                targetStock=round(target, 2),
                currentStock=round(current, 2),
                suggestedPurchase=round(purchase, 2),
                estimatedCostIdr=round(purchase * ingredient.unitCostIdr),
                belowMinimumStock=current < ingredient.minimumStock,
                reliable=result.reliable and result.daily is not None,
                note=note,
            )
        )
    return StockAdviceResponse(
        asOfDate=request.asOfDate,
        items=items,
        totalEstimatedCostIdr=sum(item.estimatedCostIdr for item in items),
        modelVersion=loaded.manifest.model_version,
        serviceLevel=loaded.manifest.service_level,
    )


class ForecastRuntime:
    """Mengelola state model secara atomik dengan graceful degradation saat startup."""

    def __init__(
        self,
        settings: ForecastSettings,
        *,
        loader: ArtifactLoader | None = None,
        initial_model: LoadedForecastModel | None = None,
    ):
        self.settings = settings
        self._loader = loader or ArtifactLoader(settings)
        self._loaded: LoadedForecastModel | None = initial_model
        self._last_error: str | None = None

    async def startup(self) -> None:
        if self._loaded is not None:
            return
        if not self.settings.forecast_enabled:
            self._last_error = 'FORECAST_DISABLED'
            return
        try:
            loaded = await anyio.to_thread.run_sync(self._loader.load)
        except ArtifactError as exc:
            # Jangan jatuhkan startup monolith (chatbot tetap hidup).
            self._last_error = str(exc)
            logger.warning(json.dumps({'msg': 'forecast_model_unavailable', 'error': str(exc)}))
            return
        self._set_loaded(loaded, 'forecast_model_loaded')

    async def reload(self) -> LoadedForecastModel:
        if not self.settings.forecast_enabled:
            raise ModelUnavailableError('Modul forecast dinonaktifkan.')
        loaded = await anyio.to_thread.run_sync(self._loader.load)
        self._set_loaded(loaded, 'forecast_model_reloaded')
        return loaded

    def _set_loaded(self, loaded: LoadedForecastModel, message: str) -> None:
        self._loaded = loaded
        self._last_error = None
        logger.info(
            json.dumps(
                {
                    'msg': message,
                    'model_version': loaded.manifest.model_version,
                    'source': loaded.source,
                    'warning': loaded.warning,
                }
            )
        )

    def health(self) -> ForecastHealth:
        if self._loaded is None:
            return ForecastHealth(ready=False, error=self._last_error)
        return ForecastHealth(
            ready=True,
            modelVersion=self._loaded.manifest.model_version,
            source=self._loaded.source,
            sklearnVersion=self._loaded.manifest.sklearn_version,
            warning=self._loaded.warning,
        )

    def _require_model(self) -> LoadedForecastModel:
        if not self.settings.forecast_enabled or self._loaded is None:
            raise ModelUnavailableError('Model forecast belum siap.')
        return self._loaded

    def _compute(self, loaded: LoadedForecastModel, request: ForecastRequest):
        return forecast_ingredients(
            loaded, request, max_history_days=self.settings.forecast_max_history_days
        )

    async def predict(self, request: ForecastRequest) -> ForecastResponse:
        loaded = self._require_model()
        started = time.perf_counter()
        results, dates = await anyio.to_thread.run_sync(self._compute, loaded, request)
        response = to_forecast_response(request, results, dates, loaded)
        self._log('forecast_predict', request, results, loaded, started)
        return response

    async def advise(self, request: ForecastRequest) -> StockAdviceResponse:
        loaded = self._require_model()
        if any(item.currentStock is None for item in request.ingredients):
            raise InvalidForecastRequest('currentStock wajib diisi untuk semua bahan.')
        started = time.perf_counter()
        results, _ = await anyio.to_thread.run_sync(self._compute, loaded, request)
        response = build_advice(request, results, loaded)
        self._log('forecast_stock_advice', request, results, loaded, started)
        return response

    def _log(
        self,
        message: str,
        request: ForecastRequest,
        results: list[_Result],
        loaded: LoadedForecastModel,
        started: float,
    ) -> None:
        # Privasi/operasional: hanya jumlah dan label, tanpa nama bahan atau stok.
        logger.info(
            json.dumps(
                {
                    'msg': message,
                    'tenant_id': request.tenantId,
                    'ingredients': len(request.ingredients),
                    'history_days': len(request.ingredients[0].usage),
                    'groups': dict(Counter(result.group for result in results)),
                    'model_version': loaded.manifest.model_version,
                    'latency_ms': round((time.perf_counter() - started) * 1000, 2),
                }
            )
        )
