"""Pelabelan intent setelah giliran: aturan tool, lalu model ringan, lalu LLM (rencana-intent.md).

Berjalan di latar belakang sehingga tidak menunda balasan. Model dimuat dari S3 atau folder
lokal seperti modul sentimen; bila tidak tersedia (atau scikit-learn tidak terpasang), pesan
yang tidak tertangani aturan langsung dilabeli LLM.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import anyio
from pydantic import BaseModel, Field

from app.chatbot.config import Settings
from app.chatbot.intent import (
    INTENT_VERSION,
    LABELS,
    Intent,
    IntentResult,
    info_topic,
    intents_from_tools,
    is_general_task,
    is_unanswered,
    llm_messages,
    parse_llm_intent,
    parse_llm_secondary,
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

RouteName = Literal[
    'out_of_scope_guard',
    'complaint_escalation',
    'restaurant_info_lookup',
    'catalog_discovery',
    'order_cart_flow',
    'greeting_flow',
    'general_agent',
]

INTENT_TO_ROUTE: dict[Intent, RouteName] = {
    'di_luar_topik': 'out_of_scope_guard',
    'keluhan': 'complaint_escalation',
    'info_resto': 'restaurant_info_lookup',
    'tanya_menu': 'catalog_discovery',
    'pemesanan': 'order_cart_flow',
    'sapaan_penutup': 'greeting_flow',
}


@dataclass(frozen=True)
class RouteDecision:
    intent: Intent | None
    route: RouteName
    confidence: float | None
    model_version: str | None = None
    short_circuit: bool = False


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

    async def route_intent(
        self, previous: str, message: str, menu_names: tuple[str, ...]
    ) -> Intent | None:
        loaded, threshold = self._loaded, self.threshold
        if loaded is None or threshold is None:
            return None
        try:
            label, score = await anyio.to_thread.run_sync(
                self._predict, loaded, menu_names, previous, message
            )
        except Exception:
            logger.warning('intent_routing_unavailable')
            return None
        return label if score >= threshold else None

    async def route_message(
        self, previous: str, message: str, menu_names: tuple[str, ...]
    ) -> RouteDecision:
        """Klasifikasikan intent sebelum LLM menjawab dan tentukan alur routing."""
        loaded = self._loaded
        threshold = self.threshold
        if loaded is None or not self.settings.intent_enabled:
            if is_general_task(message):
                return RouteDecision(
                    intent='di_luar_topik',
                    route='out_of_scope_guard',
                    confidence=1.0,
                    short_circuit=True,
                )
            return RouteDecision(intent=None, route='general_agent', confidence=None)

        predicted, confidence = await anyio.to_thread.run_sync(
            self._predict, loaded, menu_names, previous, message
        )
        rounded_conf = round(confidence, 4)
        version = loaded.manifest.model_version
        short_circuit_min_conf = threshold if threshold is not None else 0.70
        route_min_conf = 0.50

        masker = _masker(menu_names)
        mentions_menu = '<MENU>' in masker(message)
        has_domain_keyword = info_topic(message) != 'lainnya'

        if is_general_task(message) and not mentions_menu and not has_domain_keyword:
            return RouteDecision(
                intent='di_luar_topik',
                route='out_of_scope_guard',
                confidence=rounded_conf if predicted == 'di_luar_topik' else max(rounded_conf, 0.9),
                model_version=version,
                short_circuit=True,
            )

        if confidence < route_min_conf:
            return RouteDecision(
                intent=predicted,
                route='general_agent',
                confidence=rounded_conf,
                model_version=version,
                short_circuit=False,
            )

        selected_route = INTENT_TO_ROUTE.get(predicted, 'general_agent')
        if selected_route == 'out_of_scope_guard':
            can_short_circuit = (
                confidence >= short_circuit_min_conf
                and not mentions_menu
                and not has_domain_keyword
            )
            return RouteDecision(
                intent=predicted,
                route=selected_route if can_short_circuit else 'general_agent',
                confidence=rounded_conf,
                model_version=version,
                short_circuit=can_short_circuit,
            )

        return RouteDecision(
            intent=predicted,
            route=selected_route,
            confidence=rounded_conf,
            model_version=version,
            short_circuit=False,
        )

    async def _ask_llm(
        self, previous: str, message: str
    ) -> tuple[Intent | None, tuple[Intent, ...], int, int]:
        assert self.llm is not None
        raw, usage = await self.llm.complete_json(llm_messages(previous, message), LLM_MAX_TOKENS)
        intent = parse_llm_intent(raw)
        secondary = parse_llm_secondary(raw, intent) if intent else ()
        return intent, secondary, usage.input_tokens, usage.output_tokens

    async def label(
        self,
        tools: list[str],
        previous: str,
        message: str,
        menu_names: tuple[str, ...],
        reply: str = '',
    ) -> IntentResult | None:
        """Label satu pesan pelanggan beserta label kedua, topik info, dan tanda tak terjawab."""
        result = await self._label(tools, previous, message, menu_names)
        if result is None:
            return None
        labels = (result.intent, *result.secondary)
        return replace(
            result,
            topic=info_topic(message) if 'info_resto' in labels else None,
            unanswered=is_unanswered(reply),
        )

    async def _label(
        self, tools: list[str], previous: str, message: str, menu_names: tuple[str, ...]
    ) -> IntentResult | None:
        sampled = 'acak' if self._rng.random() < self.settings.intent_review_sample_rate else None
        rules = intents_from_tools(tools, strong_only=True)
        hints = intents_from_tools(tools)
        if rules:
            others = tuple(label for label in hints if label != rules[0])
            return IntentResult(rules[0], 'aturan', 1.0, review_reason=sampled, secondary=others)
        result = await self._predict_or_ask(previous, message, menu_names, sampled)
        if result is None and hints:
            # Tanpa model dan LLM: pakai tool pencarian sebagai cadangan.
            return IntentResult(hints[0], 'aturan', None, review_reason=sampled)
        return result

    async def _predict_or_ask(
        self, previous: str, message: str, menu_names: tuple[str, ...], sampled: str | None
    ) -> IntentResult | None:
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
                llm_intent, secondary, tokens_in, tokens_out = await self._ask_llm(
                    previous, message
                )
            except LLMError as error:
                logger.warning(json.dumps({'msg': 'intent_llm_failed', 'error': str(error)}))
                llm_intent, secondary, tokens_in, tokens_out = None, (), 0, 0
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
                    secondary=secondary,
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
