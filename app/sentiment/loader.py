"""Pemuat artefak model sentimen dari S3 (via boto3) atau path lokal dengan verifikasi SHA-256."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sklearn

from app.core.artifacts import (
    ArtifactError,
    S3Location,
    create_s3_client,
    fetch_s3_artifact,
    load_verified_joblib,
    local_artifact,
    sha256_file,
)
from app.sentiment.config import SentimentSettings
from app.sentiment.features import FEATURE_SCHEMA_VERSION
from app.sentiment.schemas import ModelManifest

__all__ = [
    'ArtifactError',
    'ArtifactLoader',
    'LoadedModel',
    'current_sklearn_version',
    'sha256_file',
    'verify_and_load_local',
]


@dataclass(frozen=True)
class LoadedModel:
    model: Any
    manifest: ModelManifest
    source: str


def verify_and_load_local(manifest_path: Path, model_path: Path, *, source: str) -> LoadedModel:
    if not manifest_path.is_file():
        raise ArtifactError(f'Manifest tidak ditemukan: {manifest_path}')
    if not model_path.is_file():
        raise ArtifactError(f'File model tidak ditemukan: {model_path}')

    try:
        manifest = ModelManifest.model_validate_json(manifest_path.read_text(encoding='utf-8'))
    except Exception as exc:
        raise ArtifactError(f'Manifest tidak valid: {exc}') from exc

    if manifest.feature_schema_version != FEATURE_SCHEMA_VERSION:
        raise ArtifactError(
            f'Versi skema fitur tidak cocok: artefak={manifest.feature_schema_version}, '
            f'runtime={FEATURE_SCHEMA_VERSION}'
        )

    model = load_verified_joblib(model_path, manifest.sha256)
    if not hasattr(model, 'predict_proba'):
        raise ArtifactError('Model tidak mendukung predict_proba.')

    return LoadedModel(model=model, manifest=manifest, source=source)


class ArtifactLoader:
    """Memuat artefak model dari S3 jika terkonfigurasi, atau fallback ke path lokal."""

    def __init__(self, settings: SentimentSettings, s3_client: Any | None = None):
        self.settings = settings
        self._s3_client = s3_client

    @property
    def _location(self) -> S3Location:
        return S3Location(
            bucket=self.settings.sentiment_s3_bucket,
            access_key=self.settings.sentiment_s3_access_key,
            secret_key=self.settings.sentiment_s3_secret_key,
            latest_key=self.settings.sentiment_s3_latest_key,
            endpoint=self.settings.sentiment_s3_endpoint,
            region=self.settings.sentiment_s3_region,
        )

    def load(self) -> LoadedModel:
        if self.settings.s3_configured:
            location = self._location
            client = self._s3_client or create_s3_client(location)
            fetched = fetch_s3_artifact(client, location, Path(self.settings.sentiment_cache_dir))
        elif self.settings.sentiment_model_path.strip():
            fetched = local_artifact(Path(self.settings.sentiment_model_path.strip()))
        else:
            raise ArtifactError(
                'Sumber model belum dikonfigurasi (isi kredensial S3 atau SENTIMENT_MODEL_PATH).'
            )
        return verify_and_load_local(
            fetched.manifest_path, fetched.model_path, source=fetched.source
        )


def current_sklearn_version() -> str:
    return sklearn.__version__
