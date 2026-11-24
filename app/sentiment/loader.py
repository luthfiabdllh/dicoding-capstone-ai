"""Pemuat artefak model sentimen dari S3 (via boto3) atau path lokal dengan verifikasi SHA-256."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import boto3
import joblib
import sklearn
from botocore.config import Config as BotoConfig

from app.sentiment.config import SentimentSettings
from app.sentiment.features import FEATURE_SCHEMA_VERSION
from app.sentiment.schemas import ModelManifest


class ArtifactError(Exception):
    """Galat saat mengunduh, memverifikasi, atau memuat artefak model."""


@dataclass(frozen=True)
class LoadedModel:
    model: Any
    manifest: ModelManifest
    source: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            digest.update(chunk)
    return digest.hexdigest()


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

    actual_sha = sha256_file(model_path)
    if actual_sha.lower() != manifest.sha256.lower():
        raise ArtifactError('Verifikasi SHA-256 artefak model gagal.')

    try:
        model = joblib.load(model_path)
    except Exception as exc:
        raise ArtifactError(f'Gagal memuat joblib model: {exc}') from exc

    if not hasattr(model, 'predict_proba'):
        raise ArtifactError('Model tidak mendukung predict_proba.')

    return LoadedModel(model=model, manifest=manifest, source=source)


class ArtifactLoader:
    """Memuat artefak model dari S3 jika terkonfigurasi, atau fallback ke path lokal."""

    def __init__(self, settings: SentimentSettings, s3_client: Any | None = None):
        self.settings = settings
        self._s3_client = s3_client

    def load(self) -> LoadedModel:
        if self.settings.s3_configured:
            return self._load_from_s3()
        if self.settings.sentiment_model_path.strip():
            return self._load_from_directory(Path(self.settings.sentiment_model_path.strip()))
        raise ArtifactError(
            'Sumber model belum dikonfigurasi (isi kredensial S3 atau SENTIMENT_MODEL_PATH).'
        )

    def _load_from_directory(self, directory: Path) -> LoadedModel:
        manifest_path = directory / 'manifest.json'
        if not manifest_path.is_file():
            raise ArtifactError(f'manifest.json tidak ditemukan di {directory}')
        manifest_raw = json.loads(manifest_path.read_text(encoding='utf-8'))
        model_filename = Path(str(manifest_raw.get('model_key', 'model.joblib'))).name
        model_path = directory / model_filename
        return verify_and_load_local(manifest_path, model_path, source=f'local:{directory}')

    def _get_s3_client(self) -> Any:
        if self._s3_client is not None:
            return self._s3_client
        kwargs: dict[str, Any] = {
            'region_name': self.settings.sentiment_s3_region or 'auto',
            'aws_access_key_id': self.settings.sentiment_s3_access_key,
            'aws_secret_access_key': self.settings.sentiment_s3_secret_key,
            'config': BotoConfig(connect_timeout=5, read_timeout=15, retries={'max_attempts': 2}),
        }
        if self.settings.sentiment_s3_endpoint.strip():
            kwargs['endpoint_url'] = self.settings.sentiment_s3_endpoint.strip()
        return boto3.client('s3', **kwargs)

    def _load_from_s3(self) -> LoadedModel:
        client = self._get_s3_client()
        bucket = self.settings.sentiment_s3_bucket.strip()
        latest_key = self.settings.sentiment_s3_latest_key.strip()

        try:
            latest_obj = client.get_object(Bucket=bucket, Key=latest_key)
            latest_data = json.loads(latest_obj['Body'].read().decode('utf-8'))
            manifest_key = str(latest_data['manifestKey'])
        except Exception as exc:
            raise ArtifactError(f'Gagal membaca pointer S3 {latest_key}: {exc}') from exc

        cache_root = Path(self.settings.sentiment_cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)

        try:
            manifest_bytes = client.get_object(Bucket=bucket, Key=manifest_key)['Body'].read()
            manifest = ModelManifest.model_validate_json(manifest_bytes.decode('utf-8'))
        except Exception as exc:
            raise ArtifactError(f'Gagal membaca manifest S3 {manifest_key}: {exc}') from exc

        version_dir = cache_root / manifest.model_version
        version_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = version_dir / 'manifest.json'
        model_path = version_dir / 'model.joblib'
        manifest_path.write_bytes(manifest_bytes)

        # Pakai cache lokal jika sudah ada dan SHA-256 cocok; jika tidak, unduh ulang dari S3.
        if not model_path.is_file() or sha256_file(model_path).lower() != manifest.sha256.lower():
            try:
                obj = client.get_object(Bucket=bucket, Key=manifest.model_key)
                model_bytes = obj['Body'].read()
            except Exception as exc:
                msg = f'Gagal mengunduh model S3 {manifest.model_key}: {exc}'
                raise ArtifactError(msg) from exc
            tmp_path = version_dir / 'model.joblib.tmp'
            tmp_path.write_bytes(model_bytes)
            tmp_path.replace(model_path)

        return verify_and_load_local(
            manifest_path,
            model_path,
            source=f's3://{bucket}/{manifest.model_key}',
        )


def current_sklearn_version() -> str:
    return sklearn.__version__
