"""Pelabelan intent setelah giliran: aturan tool, lalu model ringan, lalu LLM (rencana-intent.md).

Berjalan di latar belakang sehingga tidak menunda balasan. Model dimuat dari S3 atau folder
lokal seperti modul sentimen; bila tidak tersedia (atau scikit-learn tidak terpasang), pesan
yang tidak tertangani aturan langsung dilabeli LLM.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import anyio
from pydantic import BaseModel, Field

from app.chatbot.config import Settings
from app.chatbot.intent import (
    INTENT_VERSION,
    LABELS,
    Intent,
    IntentResult,
    intent_from_tools,
    llm_messages,
    parse_llm_intent,
)
from app.chatbot.llm.base import LLM, LLMError
from app.core.artifacts import (
    ArtifactError,
    S3Location,
    create_s3_client,
    fetch_s3_artifact,
    load_verified_joblib,
    local_artifact,
)
from app.core.logging import configure_json_logger

logger = configure_json_logger('chatbot')

# Model penalaran menghitung token berpikir sebagai output.
LLM_MAX_TOKENS = 800


class IntentManifest(BaseModel):
    model_version: str = Field(min_length=1, max_length=64)
    intent_version: str
    feature_schema_version: str
    sklearn_version: str
    model_key: str = 'model.joblib'
    sha256: str = Field(min_length=64, max_length=64)
    labels: list[str]
    threshold: float = Field(gt=0, le=1)
    trained_at: str = ''


@dataclass(frozen=True)
class LoadedIntentModel:
    model: Any
    manifest: IntentManifest
    source: str
    warning: str | None = None


def load_intent_model(settings: Settings, s3_client: Any | None = None) -> LoadedIntentModel:
    location = S3Location(
        bucket=settings.intent_s3_bucket,
        access_key=settings.intent_s3_access_key,
        secret_key=settings.intent_s3_secret_key,
        latest_key=settings.intent_s3_latest_key,
        endpoint=settings.intent_s3_endpoint,
        region=settings.intent_s3_region,
    )
    if settings.intent_model_path.strip():
        fetched = local_artifact(Path(settings.intent_model_path.strip()))
    elif location.configured:
        client = s3_client or create_s3_client(location)
        fetched = fetch_s3_artifact(client, location, Path(settings.intent_cache_dir))
    else:
        raise ArtifactError('Sumber model intent belum dikonfigurasi (INTENT_MODEL_PATH atau S3).')

    try:
        manifest = IntentManifest.model_validate_json(
            fetched.manifest_path.read_text(encoding='utf-8')
        )
    except Exception as exc:
        raise ArtifactError(f'Manifest intent tidak valid: {exc}') from exc
    try:
        import sklearn

        from app.chatbot.intent_features import FEATURE_SCHEMA_VERSION
    except ImportError as exc:
        raise ArtifactError(f'scikit-learn tidak terpasang: {exc}') from exc
    if manifest.intent_version != INTENT_VERSION:
        raise ArtifactError(
            f'Versi label tidak cocok: artefak={manifest.intent_version}, runtime={INTENT_VERSION}'
        )
    if manifest.feature_schema_version != FEATURE_SCHEMA_VERSION:
        raise ArtifactError(
            f'Versi skema fitur tidak cocok: artefak={manifest.feature_schema_version}, '
            f'runtime={FEATURE_SCHEMA_VERSION}'
        )
    if set(manifest.labels) != set(LABELS):
        raise ArtifactError(f'Label model tidak cocok: {manifest.labels}')

    model = load_verified_joblib(fetched.model_path, manifest.sha256)
    if not hasattr(model, 'predict_proba'):
        raise ArtifactError('Model intent tidak mendukung predict_proba.')
    warning = None
    if manifest.sklearn_version != sklearn.__version__:
        warning = f'scikit-learn artefak {manifest.sklearn_version}, runtime {sklearn.__version__}'
    return LoadedIntentModel(model, manifest, fetched.source, warning)


@lru_cache(maxsize=32)
def _masker(menu_names: tuple[str, ...]):
    from app.chatbot.intent_features import MenuMasker

    return MenuMasker(menu_names)


class IntentLabeler:
    def __init__(
        self,
        settings: Settings,
        llm: LLM | None,
        *,
        model: LoadedIntentModel | None = None,
        s3_client: Any | None = None,
        rng: random.Random | None = None,
    ):
        self.settings = settings
        self.llm = llm
        self._loaded = model
        self._s3_client = s3_client
        self._last_error: str | None = None
        self._rng = rng or random.Random()

    async def startup(self) -> None:
        if self._loaded is not None or not self.settings.intent_enabled:
            return
        try:
            await self.reload()
        except ArtifactError as error:
            # Tanpa model, pelabelan tetap jalan lewat aturan + LLM.
            self._last_error = str(error)
            logger.warning(json.dumps({'msg': 'intent_model_unavailable', 'error': str(error)}))

    async def reload(self) -> LoadedIntentModel:
        loaded = await anyio.to_thread.run_sync(load_intent_model, self.settings, self._s3_client)
        self._loaded, self._last_error = loaded, None
        logger.info(
            json.dumps(
                {
                    'msg': 'intent_model_loaded',
                    'model_version': loaded.manifest.model_version,
                    'source': loaded.source,
                    'warning': loaded.warning,
                }
            )
        )
        return loaded

    def health(self) -> dict:
        loaded = self._loaded
        return {
            'enabled': self.settings.intent_enabled,
            'model_ready': loaded is not None,
            'model_version': loaded.manifest.model_version if loaded else None,
            'threshold': self.threshold,
            'llm_fallback': self.settings.intent_llm_fallback and self.llm is not None,
            'warning': loaded.warning if loaded else None,
            'error': self._last_error,
        }

    @property
    def threshold(self) -> float | None:
        if self.settings.intent_threshold is not None:
            return self.settings.intent_threshold
        return self._loaded.manifest.threshold if self._loaded else None

    def _predict(
        self, loaded: LoadedIntentModel, menu_names: tuple[str, ...], previous: str, message: str
    ) -> tuple[Intent, float]:
        masker = _masker(menu_names)
        probabilities = loaded.model.predict_proba([(masker(previous), masker(message))])[0]
        best = int(probabilities.argmax())
        return str(loaded.model.classes_[best]), float(probabilities[best])

    async def _ask_llm(self, previous: str, message: str) -> tuple[Intent | None, int, int]:
        assert self.llm is not None
        raw, usage = await self.llm.complete_json(llm_messages(previous, message), LLM_MAX_TOKENS)
        return parse_llm_intent(raw), usage.input_tokens, usage.output_tokens

    async def label(
        self, tools: list[str], previous: str, message: str, menu_names: tuple[str, ...]
    ) -> IntentResult | None:
        """Label satu pesan pelanggan; None bila tidak ada sumber yang bisa melabeli."""
        sampled = 'acak' if self._rng.random() < self.settings.intent_review_sample_rate else None
        rule = intent_from_tools(tools)
        if rule is not None:
            return IntentResult(rule, 'aturan', 1.0, review_reason=sampled)

        loaded, threshold = self._loaded, self.threshold
        model_intent = model_confidence = None
        version = loaded.manifest.model_version if loaded else None
        if loaded is not None:
            model_intent, model_confidence = await anyio.to_thread.run_sync(
                self._predict, loaded, menu_names, previous, message
            )
            if threshold is not None and model_confidence >= threshold:
                return IntentResult(
                    model_intent,
                    'model',
                    round(model_confidence, 4),
                    version,
                    model_intent,
                    round(model_confidence, 4),
                    review_reason=sampled,
                )

        if self.settings.intent_llm_fallback and self.llm is not None:
            try:
                llm_intent, tokens_in, tokens_out = await self._ask_llm(previous, message)
            except LLMError as error:
                logger.warning(json.dumps({'msg': 'intent_llm_failed', 'error': str(error)}))
                llm_intent, tokens_in, tokens_out = None, 0, 0
            cost = (
                tokens_in * self.settings.llm_price_input_per_mtok
                + tokens_out * self.settings.llm_price_output_per_mtok
            ) / 1_000_000
            if llm_intent is not None:
                return IntentResult(
                    llm_intent,
                    'llm',
                    None,
                    version,
                    model_intent,
                    None if model_confidence is None else round(model_confidence, 4),
                    llm_intent,
                    tokens_in,
                    tokens_out,
                    cost,
                    review_reason='sulit',
                )
        else:
            tokens_in = tokens_out = 0
            cost = 0.0

        if model_intent is None:
            return None
        # LLM gagal atau dimatikan: pakai prediksi model walau kurang yakin, dan tandai.
        return IntentResult(
            model_intent,
            'model',
            round(model_confidence, 4),
            version,
            model_intent,
            round(model_confidence, 4),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost,
            review_reason='sulit',
        )
