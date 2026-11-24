"""Utilitas keamanan bersama untuk verifikasi token layanan internal."""

from __future__ import annotations

import hashlib
import hmac


def safe_token_equal(left: str, right: str) -> bool:
    """Perbandingan token constant-time berbasis SHA-256 (anti timing-attack)."""
    left_digest = hashlib.sha256(left.encode('utf-8')).digest()
    right_digest = hashlib.sha256(right.encode('utf-8')).digest()
    return hmac.compare_digest(left_digest, right_digest)
