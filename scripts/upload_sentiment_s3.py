"""Unggah artefak model sentimen (`model.joblib`, `manifest.json`, `latest.json`) ke S3.

Contoh penggunaan:
    # Cek tanpa mengunggah (verifikasi SHA-256 & payload S3)
    .venv/bin/python scripts/upload_sentiment_s3.py \\
        --artifact-dir artifacts/m6-v1.0.0 --dry-run

    # Unggah ke bucket S3 memakai env SENTIMENT_S3_* (atau fallback S3_*)
    .venv/bin/python scripts/upload_sentiment_s3.py \\
        --artifact-dir artifacts/m6-v1.0.0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import boto3
from botocore.config import Config as BotoConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.sentiment.loader import verify_and_load_local  # noqa: E402


def _env_first(*names: str, default: str = '') -> str:
    for name in names:
        val = os.getenv(name, '').strip()
        if val:
            return val
    return default


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Verifikasi dan unggah artefak model sentimen ke S3.'
    )
    parser.add_argument('--artifact-dir', type=Path, required=True)
    parser.add_argument('--env-file', type=Path, default=None)
    parser.add_argument('--s3-prefix', default='sentiment/models')
    parser.add_argument('--latest-key', default='sentiment/models/latest.json')
    parser.add_argument('--no-update-latest', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    if args.env_file is not None and args.env_file.is_file():
        for raw_line in args.env_file.read_text(encoding='utf-8').splitlines():
            line = raw_line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, val = line.split('=', 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and val and key not in os.environ:
                os.environ[key] = val

    manifest_path = args.artifact_dir / 'manifest.json'
    model_path = args.artifact_dir / 'model.joblib'

    # Pastikan artefak valid, SHA-256 cocok, dan bisa di-load sebelum menyentuh S3.
    loaded = verify_and_load_local(manifest_path, model_path, source=f'local:{args.artifact_dir}')
    manifest = loaded.manifest
    version = manifest.model_version

    manifest_key = f'{args.s3_prefix.rstrip("/")}/{version}/manifest.json'
    model_key = manifest.model_key
    latest_payload = json.dumps(
        {'version': version, 'manifestKey': manifest_key},
        indent=2,
    ).encode('utf-8')

    plan = {
        'version': version,
        'sha256': manifest.sha256,
        'uploads': [
            {'file': str(model_path), 'key': model_key, 'bytes': model_path.stat().st_size},
            {'file': str(manifest_path), 'key': manifest_key},
            *(
                []
                if args.no_update_latest
                else [{'file': '<generated latest.json>', 'key': args.latest_key}]
            ),
        ],
    }

    if args.dry_run:
        print(json.dumps({'dryRun': True, **plan}, indent=2))
        return 0

    bucket = _env_first('SENTIMENT_S3_BUCKET', 'S3_BUCKET')
    access_key = _env_first('SENTIMENT_S3_ACCESS_KEY', 'S3_ACCESS_KEY')
    secret_key = _env_first('SENTIMENT_S3_SECRET_KEY', 'S3_SECRET_KEY')
    endpoint = _env_first('SENTIMENT_S3_ENDPOINT', 'S3_ENDPOINT')
    region = _env_first('SENTIMENT_S3_REGION', 'S3_REGION', default='auto')

    if not bucket or not access_key or not secret_key:
        print(
            'Kredensial S3 belum lengkap. Isi SENTIMENT_S3_BUCKET/ACCESS_KEY/SECRET_KEY '
            '(atau S3_BUCKET/S3_ACCESS_KEY/S3_SECRET_KEY).',
            file=sys.stderr,
        )
        return 1

    client_kwargs: dict = {
        'region_name': region,
        'aws_access_key_id': access_key,
        'aws_secret_access_key': secret_key,
        'config': BotoConfig(connect_timeout=5, read_timeout=30, retries={'max_attempts': 3}),
    }
    if endpoint:
        client_kwargs['endpoint_url'] = endpoint

    client = boto3.client('s3', **client_kwargs)

    # Urutan aman: upload model.joblib -> manifest.json -> latest.json (pointer terakhir).
    client.put_object(
        Bucket=bucket,
        Key=model_key,
        Body=model_path.read_bytes(),
        ContentType='application/octet-stream',
    )
    client.put_object(
        Bucket=bucket,
        Key=manifest_key,
        Body=manifest_path.read_bytes(),
        ContentType='application/json',
    )
    if not args.no_update_latest:
        client.put_object(
            Bucket=bucket,
            Key=args.latest_key,
            Body=latest_payload,
            ContentType='application/json',
        )

    print(json.dumps({'uploaded': True, 'bucket': bucket, **plan}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
