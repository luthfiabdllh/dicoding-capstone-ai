"""Pemuat artefak model forecasting dari S3 (via boto3) atau folder lokal, dengan SHA-256."""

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
)
from app.forecast.config import ForecastSettings
from app.forecast.features import FEATURE_SCHEMA_VERSION
from app.forecast.schemas import ForecastManifest

__all__ = ['ArtifactError', 'ArtifactLoader', 'LoadedForecastModel', 'verify_and_load_local']


@dataclass(frozen=True)
class LoadedForecastModel:
    model: Any
    manifest: ForecastManifest
    source: str
    # Terisi bila versi scikit-learn pelatihan berbeda dari runtime (hasil perlu diperiksa).
    warning: str | None = None


def _minor(version: str) -> str:
    return '.'.join(version.split('.')[:2])


def verify_and_load_local(
    manifest_path: Path, model_path: Path, *, source: str
) -> LoadedForecastModel:
    if not manifest_path.is_file():
        raise ArtifactError(f'Manifest tidak ditemukan: {manifest_path}')
    try:
        manifest = ForecastManifest.model_validate_json(manifest_path.read_text(encoding='utf-8'))
    except Exception as exc:
        raise ArtifactError(f'Manifest tidak valid: {exc}') from exc
    if manifest.feature_schema_version != FEATURE_SCHEMA_VERSION:
        raise ArtifactError(
            f'Versi skema fitur tidak cocok: artefak={manifest.feature_schema_version}, '
            f'runtime={FEATURE_SCHEMA_VERSION}'
        )
    model = load_verified_joblib(model_path, manifest.sha256)
    if not hasattr(model, 'predict'):
        raise ArtifactError('Model tidak mendukung predict.')
    expected = getattr(model, 'n_features_in_', len(manifest.columns))
    if expected != len(manifest.columns):
        raise ArtifactError(
            f'Jumlah fitur model ({expected}) tidak cocok '
            f'dengan manifest ({len(manifest.columns)}).'
        )
    warning = None
    if _minor(manifest.sklearn_version) != _minor(sklearn.__version__):
        warning = (
            f'scikit-learn pelatihan {manifest.sklearn_version} berbeda dari runtime '
            f'{sklearn.__version__}; verifikasi hasil.'
        )
    return LoadedForecastModel(model, manifest, source, warning)


class ArtifactLoader:
    """Memuat artefak dari S3 jika terkonfigurasi, atau dari folder lokal."""

    def __init__(self, settings: ForecastSettings, s3_client: Any | None = None):
        self.settings = settings
        self._s3_client = s3_client

    @property
    def _location(self) -> S3Location:
        return S3Location(
            bucket=self.settings.forecast_s3_bucket,
            access_key=self.settings.forecast_s3_access_key,
            secret_key=self.settings.forecast_s3_secret_key,
            latest_key=self.settings.forecast_s3_latest_key,
            endpoint=self.settings.forecast_s3_endpoint,
            region=self.settings.forecast_s3_region,
        )

    def load(self) -> LoadedForecastModel:
        if self.settings.forecast_model_path.strip():
            fetched = local_artifact(Path(self.settings.forecast_model_path.strip()))
        elif self.settings.s3_configured:
            location = self._location
            client = self._s3_client or create_s3_client(location)
            fetched = fetch_s3_artifact(client, location, Path(self.settings.forecast_cache_dir))
        else:
            raise ArtifactError(
                'Sumber model belum dikonfigurasi (isi FORECAST_MODEL_PATH atau kredensial S3).'
            )
        return verify_and_load_local(
            fetched.manifest_path, fetched.model_path, source=fetched.source
        )
