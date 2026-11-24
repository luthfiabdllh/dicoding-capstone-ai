"""Runtime layanan sentimen: lifecycle, inferensi non-blocking, dan logging tanpa PII."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence

import anyio

from app.sentiment.config import SentimentSettings
from app.sentiment.loader import ArtifactError, ArtifactLoader, LoadedModel
from app.sentiment.schemas import (
    BatchPredictItem,
    BatchPredictResultItem,
    PredictResponse,
    SentimentHealth,
    SentimentLabel,
)

logger = logging.getLogger('sentiment')


def _configure_logging() -> None:
    if logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


class ModelUnavailableError(Exception):
    """Dilempar saat model belum siap atau dinonaktifkan."""


def map_probability(
    prob_positive: float, *, low: float, high: float, model_version: str
) -> PredictResponse:
    p = min(1.0, max(0.0, float(prob_positive)))
    if p > high:
        label: SentimentLabel = 'positive'
        confidence = p
        needs_review = False
    elif p < low:
        label = 'negative'
        confidence = 1.0 - p
        needs_review = False
    else:
        label = 'neutral'
        confidence = max(p, 1.0 - p)
        needs_review = True

    return PredictResponse(
        label=label,
        probPositive=round(p, 3),
        confidence=round(confidence, 3),
        needsReview=needs_review,
        modelVersion=model_version,
    )


class SentimentRuntime:
    """Mengelola state model secara atomik dengan graceful degradation saat startup."""

    def __init__(
        self,
        settings: SentimentSettings,
        *,
        loader: ArtifactLoader | None = None,
        initial_model: LoadedModel | None = None,
    ):
        _configure_logging()
        self.settings = settings
        self._loader = loader or ArtifactLoader(settings)
        self._loaded: LoadedModel | None = initial_model
        self._last_error: str | None = None

    async def startup(self) -> None:
        if self._loaded is not None:
            return
        if not self.settings.sentiment_enabled:
            self._last_error = 'SENTIMENT_DISABLED'
            return
        try:
            loaded = await anyio.to_thread.run_sync(self._loader.load)
            self._loaded = loaded
            self._last_error = None
            logger.info(
                json.dumps(
                    {
                        'msg': 'sentiment_model_loaded',
                        'model_version': loaded.manifest.model_version,
                        'source': loaded.source,
                    }
                )
            )
        except ArtifactError as exc:
            # Graceful degradation: jangan jatuhkan startup aplikasi (chatbot tetap hidup).
            self._last_error = str(exc)
            logger.warning(
                json.dumps({'msg': 'sentiment_model_unavailable', 'error': self._last_error})
            )

    async def reload(self) -> LoadedModel:
        if not self.settings.sentiment_enabled:
            raise ModelUnavailableError('Modul sentimen dinonaktifkan.')
        loaded = await anyio.to_thread.run_sync(self._loader.load)
        self._loaded = loaded
        self._last_error = None
        logger.info(
            json.dumps(
                {
                    'msg': 'sentiment_model_reloaded',
                    'model_version': loaded.manifest.model_version,
                    'source': loaded.source,
                }
            )
        )
        return loaded

    def health(self) -> SentimentHealth:
        if self._loaded is None:
            return SentimentHealth(ready=False, error=self._last_error)
        return SentimentHealth(
            ready=True,
            modelVersion=self._loaded.manifest.model_version,
            source=self._loaded.source,
        )

    def _require_model(self) -> LoadedModel:
        if not self.settings.sentiment_enabled or self._loaded is None:
            raise ModelUnavailableError('Model sentimen belum siap.')
        return self._loaded

    def _predict_sync(self, loaded: LoadedModel, texts: Sequence[str]) -> list[float]:
        probs = loaded.model.predict_proba(list(texts))[:, 1]
        return [float(x) for x in probs]

    async def predict(
        self, text: str, *, tenant_id: str | None = None, review_id: str | None = None
    ) -> PredictResponse:
        loaded = self._require_model()
        started = time.perf_counter()
        probs = await anyio.to_thread.run_sync(self._predict_sync, loaded, [text])
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        band = loaded.manifest.neutral_band
        result = map_probability(
            probs[0],
            low=band.low,
            high=band.high,
            model_version=loaded.manifest.model_version,
        )
        # Privasi: teks komentar dilarang masuk log.
        logger.info(
            json.dumps(
                {
                    'msg': 'sentiment_predict',
                    'tenant_id': tenant_id,
                    'review_id': review_id,
                    'label': result.label,
                    'confidence': result.confidence,
                    'needs_review': result.needsReview,
                    'model_version': result.modelVersion,
                    'latency_ms': latency_ms,
                }
            )
        )
        return result

    async def predict_batch(
        self, items: Sequence[BatchPredictItem]
    ) -> list[BatchPredictResultItem]:
        loaded = self._require_model()
        started = time.perf_counter()
        probs = await anyio.to_thread.run_sync(
            self._predict_sync, loaded, [item.text for item in items]
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        band = loaded.manifest.neutral_band
        results: list[BatchPredictResultItem] = []
        for item, prob in zip(items, probs, strict=True):
            mapped = map_probability(
                prob,
                low=band.low,
                high=band.high,
                model_version=loaded.manifest.model_version,
            )
            results.append(
                BatchPredictResultItem(
                    reviewId=item.reviewId,
                    label=mapped.label,
                    probPositive=mapped.probPositive,
                    confidence=mapped.confidence,
                    needsReview=mapped.needsReview,
                    modelVersion=mapped.modelVersion,
                )
            )
        logger.info(
            json.dumps(
                {
                    'msg': 'sentiment_predict_batch',
                    'count': len(items),
                    'model_version': loaded.manifest.model_version,
                    'latency_ms': latency_ms,
                }
            )
        )
        return results
