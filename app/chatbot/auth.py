"""Verifikasi token sesi chat yang diterbitkan Nest (kontrak-chatbot.md 2.2)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import jwt

ISSUER = 'tumbass-api'
AUDIENCE = 'tumbass-chatbot'
LEEWAY_SECONDS = 30


class ChatAuthError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ChatClaims:
    session_id: str
    tenant_id: str
    table_id: str
    token: str


def verify_chat_token(token: str, public_key: str) -> ChatClaims:
    if not public_key:
        raise ChatAuthError('CHATBOT_DISABLED', 'Chatbot belum dikonfigurasi.')
    try:
        # Algoritma dikunci ke ES256: token HS256 atau `none` selalu ditolak.
        payload = jwt.decode(
            token,
            public_key,
            algorithms=['ES256'],
            audience=AUDIENCE,
            issuer=ISSUER,
            leeway=LEEWAY_SECONDS,
            options={'require': ['exp', 'iat', 'sub', 'iss', 'aud']},
        )
    except jwt.ExpiredSignatureError as error:
        raise ChatAuthError('TOKEN_EXPIRED', 'Sesi chat sudah kedaluwarsa.') from error
    except jwt.PyJWTError as error:
        raise ChatAuthError('TOKEN_INVALID', 'Sesi chat tidak valid.') from error
    session_id, tenant_id, table_id = payload.get('sub'), payload.get('tid'), payload.get('tbl')
    if not all(_is_uuid(value) for value in (session_id, tenant_id, table_id)):
        raise ChatAuthError('TOKEN_INVALID', 'Sesi chat tidak valid.')
    return ChatClaims(session_id=session_id, tenant_id=tenant_id, table_id=table_id, token=token)


def _is_uuid(value: object) -> bool:
    # Nest selalu menerbitkan UUID; kolom penyimpanan juga bertipe UUID.
    if not isinstance(value, str):
        return False
    try:
        uuid.UUID(value)
    except ValueError:
        return False
    return True
