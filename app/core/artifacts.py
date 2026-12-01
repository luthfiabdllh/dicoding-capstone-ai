"""Unduh dan verifikasi artefak model (joblib + manifest.json) dari S3 atau folder lokal.

Dipakai modul sentimen dan chatbot (model intent). Isi manifest selain kunci umum
(`model_version`, `model_key`, `sha256`) divalidasi oleh modul pemiliknya. `boto3` dan
`joblib` diimpor saat dipakai, sehingga modul tanpa model tidak membutuhkannya.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ArtifactError(Exception):
    """Galat saat mengunduh, memverifikasi, atau memuat artefak model."""


@dataclass(frozen=True)
class S3Location:
    bucket: str
    access_key: str
    secret_key: str
    latest_key: str
    endpoint: str = ''
    region: str = 'auto'

    @property
    def configured(self) -> bool:
        return bool(self.bucket.strip() and self.access_key.strip() and self.secret_key.strip())


@dataclass(frozen=True)
class FetchedArtifact:
    manifest_path: Path
    model_path: Path
    source: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_verified_joblib(model_path: Path, expected_sha256: str) -> Any:
    if not model_path.is_file():
        raise ArtifactError(f'File model tidak ditemukan: {model_path}')
    if sha256_file(model_path).lower() != expected_sha256.lower():
        raise ArtifactError('Verifikasi SHA-256 artefak model gagal.')
    import joblib

    try:
        return joblib.load(model_path)
    except Exception as exc:
        raise ArtifactError(f'Gagal memuat joblib model: {exc}') from exc


def local_artifact(directory: Path) -> FetchedArtifact:
    """Folder berisi manifest.json dan file model yang namanya diambil dari `model_key`."""
    manifest_path = directory / 'manifest.json'
    if not manifest_path.is_file():
        raise ArtifactError(f'manifest.json tidak ditemukan di {directory}')
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except ValueError as exc:
        raise ArtifactError(f'Manifest tidak valid: {exc}') from exc
    model_filename = Path(str(manifest.get('model_key', 'model.joblib'))).name
    return FetchedArtifact(manifest_path, directory / model_filename, f'local:{directory}')


def create_s3_client(location: S3Location) -> Any:
    import boto3
    from botocore.config import Config as BotoConfig

    kwargs: dict[str, Any] = {
        'region_name': location.region or 'auto',
        'aws_access_key_id': location.access_key,
        'aws_secret_access_key': location.secret_key,
        'config': BotoConfig(connect_timeout=5, read_timeout=15, retries={'max_attempts': 2}),
    }
    if location.endpoint.strip():
        kwargs['endpoint_url'] = location.endpoint.strip()
    return boto3.client('s3', **kwargs)


def fetch_s3_artifact(client: Any, location: S3Location, cache_dir: Path) -> FetchedArtifact:
    """Ikuti pointer `latest_key` ke manifest, lalu unduh model bila cache lokal tidak cocok."""
    bucket = location.bucket.strip()
    latest_key = location.latest_key.strip()
    try:
        latest_obj = client.get_object(Bucket=bucket, Key=latest_key)
        manifest_key = str(json.loads(latest_obj['Body'].read().decode('utf-8'))['manifestKey'])
    except Exception as exc:
        raise ArtifactError(f'Gagal membaca pointer S3 {latest_key}: {exc}') from exc

    try:
        manifest_bytes = client.get_object(Bucket=bucket, Key=manifest_key)['Body'].read()
        manifest = json.loads(manifest_bytes.decode('utf-8'))
        version, model_key, sha = (
            str(manifest['model_version']),
            str(manifest['model_key']),
            str(manifest['sha256']),
        )
    except Exception as exc:
        raise ArtifactError(f'Gagal membaca manifest S3 {manifest_key}: {exc}') from exc
    if not version or '/' in version or version in {'.', '..'}:
        raise ArtifactError(f'model_version tidak valid: {version!r}')

    version_dir = cache_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = version_dir / 'manifest.json'
    model_path = version_dir / 'model.joblib'
    manifest_path.write_bytes(manifest_bytes)

    # Pakai cache lokal jika sudah ada dan SHA-256 cocok; jika tidak, unduh ulang dari S3.
    if not model_path.is_file() or sha256_file(model_path).lower() != sha.lower():
        try:
            model_bytes = client.get_object(Bucket=bucket, Key=model_key)['Body'].read()
        except Exception as exc:
            raise ArtifactError(f'Gagal mengunduh model S3 {model_key}: {exc}') from exc
        tmp_path = version_dir / 'model.joblib.tmp'
        tmp_path.write_bytes(model_bytes)
        tmp_path.replace(model_path)

    return FetchedArtifact(manifest_path, model_path, f's3://{bucket}/{model_key}')
