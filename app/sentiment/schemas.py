"""Skema kontrak HTTP dan manifest artefak untuk modul sentimen."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

SentimentLabel = Literal['positive', 'neutral', 'negative']


class NeutralBand(BaseModel):
    low: float = Field(default=0.40, ge=0.0, lt=0.5)
    high: float = Field(default=0.60, gt=0.5, le=1.0)

    @model_validator(mode='after')
    def check_order(self) -> NeutralBand:
        if self.low >= self.high:
            raise ValueError('neutral_band.low harus lebih kecil dari neutral_band.high')
        return self


class ModelManifest(BaseModel):
    model_version: str = Field(min_length=1, max_length=64)
    feature_schema_version: str = Field(min_length=1, max_length=32)
    sklearn_version: str = Field(min_length=1, max_length=32)
    model_key: str = Field(default='model.joblib', min_length=1)
    sha256: str = Field(min_length=64, max_length=64)
    neutral_band: NeutralBand = Field(default_factory=NeutralBand)
    trained_at: str = ''
    metrics: dict[str, float] = Field(default_factory=dict)


class PredictRequest(BaseModel):
    text: str = Field(min_length=1)
    tenantId: str | None = Field(default=None, max_length=64)
    reviewId: str | None = Field(default=None, max_length=64)


class PredictResponse(BaseModel):
    label: SentimentLabel
    probPositive: float
    confidence: float
    needsReview: bool
    modelVersion: str


class BatchPredictItem(BaseModel):
    reviewId: str = Field(min_length=1, max_length=64)
    tenantId: str | None = Field(default=None, max_length=64)
    text: str = Field(min_length=1)


class BatchPredictRequest(BaseModel):
    items: list[BatchPredictItem] = Field(min_length=1)


class BatchPredictResultItem(PredictResponse):
    reviewId: str


class BatchPredictResponse(BaseModel):
    results: list[BatchPredictResultItem]


class ReloadResponse(BaseModel):
    status: Literal['reloaded']
    modelVersion: str
    source: str


class SentimentHealth(BaseModel):
    ready: bool
    modelVersion: str | None = None
    source: str | None = None
    error: str | None = None
