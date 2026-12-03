"""Kontrak HTTP dan manifest artefak modul forecasting pemakaian bahan.

Layanan ini tanpa status: Nest mengirim riwayat pemakaian harian tiap bahan (dan stok saat ini
untuk saran stok), lalu layanan mengembalikan forecast dan saran. Layanan tidak menarik data
sendiri dan tidak menyimpan data tenant.
"""

from __future__ import annotations

import math
from datetime import date

from pydantic import BaseModel, Field, field_validator, model_validator

from app.forecast.features import HORIZON_DAYS, MIN_HISTORY_DAYS


class ForecastManifest(BaseModel):
    model_version: str = Field(min_length=1, max_length=64)
    feature_schema_version: str = Field(min_length=1, max_length=32)
    sklearn_version: str = Field(min_length=1, max_length=32)
    model_key: str = Field(default='model.joblib', min_length=1)
    sha256: str = Field(min_length=64, max_length=64)
    # Urutan kolom matriks fitur saat pelatihan; model hanya cocok dengan urutan ini.
    columns: list[str] = Field(min_length=1)
    # Persentil galat peramalan mingguan (per skala bahan) per kelompok, untuk safety stock.
    safety_quantiles: dict[str, float]
    service_level: float = Field(gt=0, lt=1)
    horizon_days: int = Field(default=HORIZON_DAYS, ge=1)
    min_history_days: int = Field(default=MIN_HISTORY_DAYS, ge=1)
    trained_at: str = ''
    metrics: dict[str, float] = Field(default_factory=dict)
    notes: str = ''


class IngredientInput(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    name: str = Field(default='', max_length=200)
    category: str = Field(default='', max_length=64)
    unit: str = Field(min_length=1, max_length=16)
    shelfLifeDays: int = Field(ge=1, le=3650)
    minimumStock: float = Field(default=0.0, ge=0)
    unitCostIdr: float = Field(default=0.0, ge=0)
    # Wajib untuk /stock-advice; diabaikan oleh /predict.
    currentStock: float | None = Field(default=None, ge=0)
    # Kelipatan beli (isi kemasan pemasok). Kosong = bawaan per satuan.
    purchaseStep: float | None = Field(default=None, gt=0)
    # Pemakaian harian berurutan dari yang terlama, hari terakhir = asOfDate.
    usage: list[float] = Field(min_length=MIN_HISTORY_DAYS)

    @field_validator('usage')
    @classmethod
    def usage_finite_non_negative(cls, value: list[float]) -> list[float]:
        if any(not math.isfinite(x) or x < 0 for x in value):
            raise ValueError('usage harus berisi angka >= 0')
        return value


class ForecastRequest(BaseModel):
    tenantId: str = Field(min_length=1, max_length=64)
    # Hari terakhir yang ada di `usage` (hari sebelum forecast dimulai).
    asOfDate: date
    horizonDays: int = Field(default=HORIZON_DAYS, ge=1, le=HORIZON_DAYS)
    # Kirim SEMUA bahan tenant: faktor hari dipelajari dari seluruh bahan sekaligus.
    ingredients: list[IngredientInput] = Field(min_length=1)

    @model_validator(mode='after')
    def same_history_length(self) -> ForecastRequest:
        lengths = {len(item.usage) for item in self.ingredients}
        if len(lengths) != 1:
            raise ValueError('usage semua bahan harus sepanjang sama (hari yang sama)')
        ids = [item.id for item in self.ingredients]
        if len(set(ids)) != len(ids):
            raise ValueError('id bahan harus unik')
        return self


class IngredientForecast(BaseModel):
    id: str
    group: str
    # False untuk bahan tanpa riwayat atau terlalu jarang dipakai: forecast tidak boleh diandalkan.
    reliable: bool
    daily: list[float] | None
    weeklyTotal: float | None
    # Pembanding sederhana (level bahan x faktor hari) untuk memantau model.
    baselineDaily: list[float] | None
    note: str = ''


class ForecastResponse(BaseModel):
    asOfDate: date
    dates: list[date]
    horizonDays: int
    items: list[IngredientForecast]
    modelVersion: str
    serviceLevel: float


class StockAdviceItem(BaseModel):
    id: str
    name: str
    group: str
    shelfLifeDays: int
    coverDays: int
    need: float
    safetyStock: float
    targetStock: float
    currentStock: float
    suggestedPurchase: float
    estimatedCostIdr: int
    belowMinimumStock: bool
    reliable: bool
    note: str = ''


class StockAdviceResponse(BaseModel):
    asOfDate: date
    items: list[StockAdviceItem]
    totalEstimatedCostIdr: int
    modelVersion: str
    serviceLevel: float


class ReloadResponse(BaseModel):
    status: str
    modelVersion: str
    source: str


class ForecastHealth(BaseModel):
    ready: bool
    modelVersion: str | None = None
    source: str | None = None
    sklearnVersion: str | None = None
    warning: str | None = None
    error: str | None = None
