"""Klien ke Nest. Satu panggilan konteks per giliran supaya ketersediaan selalu terbaru."""

from __future__ import annotations

from typing import Protocol

import httpx
from pydantic import ValidationError

from app.chatbot.auth import ChatAuthError, ChatClaims
from app.chatbot.catalog import ChatContext

CONTEXT_PATH = '/api/v1/internal/chatbot/context'
COMPLAINTS_PATH = '/api/v1/internal/chatbot/complaints'
RECOMMENDATIONS_PATH = '/api/v1/internal/chatbot/recommendations'
# Nest sudah memakai cadangan terlaris bila layanan rekomendasi lambat; batas ini hanya
# menjaga giliran chat bila Nest sendiri tidak menjawab.
RECOMMENDATION_TIMEOUT_SECONDS = 2.0


class UpstreamError(Exception):
    """Nest lambat atau galat; disampaikan sopan ke pelanggan tanpa mengulang tanpa batas."""


class ContextProvider(Protocol):
    async def get_context(self, claims: ChatClaims) -> ChatContext: ...


class NestContextProvider:
    def __init__(self, client: httpx.AsyncClient, service_token: str, retries: int = 1):
        self.client = client
        self.service_token = service_token
        self.retries = retries

    async def get_context(self, claims: ChatClaims) -> ChatContext:
        headers = {
            'X-Service-Token': self.service_token,
            'Authorization': f'Bearer {claims.token}',
        }
        last_error: Exception | None = None
        for _ in range(self.retries + 1):
            try:
                response = await self.client.get(CONTEXT_PATH, headers=headers)
            except httpx.TransportError as error:
                last_error = error
                continue
            if response.status_code == 401:
                code = _error_code(response)
                if code == 'CHATBOT_SERVICE_UNAUTHORIZED':
                    # Salah konfigurasi CHATBOT_SERVICE_TOKEN, bukan masalah sesi pelanggan:
                    # jangan sampai frontend membuang sesi yang sebenarnya masih sah.
                    raise UpstreamError('Nest menolak X-Service-Token')
                if code == 'CHAT_SESSION_EXPIRED':
                    raise ChatAuthError('TOKEN_EXPIRED', 'Sesi chat sudah kedaluwarsa.')
                raise ChatAuthError('TOKEN_INVALID', 'Sesi chat tidak berlaku lagi.')
            if response.status_code == 403:
                raise ChatAuthError('CHATBOT_DISABLED', 'Chatbot tidak aktif untuk restoran ini.')
            if response.status_code >= 500:
                last_error = UpstreamError(f'Nest {response.status_code}')
                continue
            if response.status_code != 200:
                raise UpstreamError(f'Nest {response.status_code}')
            try:
                return ChatContext.model_validate(response.json()['data'])
            except (ValueError, KeyError, TypeError, ValidationError) as error:
                # Bentuk konteks tidak sesuai kontrak; jangan bocor sebagai 500 polos.
                raise UpstreamError('Konteks Nest tidak sesuai kontrak') from error
        raise UpstreamError('Nest tidak dapat dihubungi') from last_error


def _error_code(response: httpx.Response) -> str | None:
    try:
        return response.json().get('error', {}).get('code')
    except ValueError:
        return None


class ComplaintSender(Protocol):
    async def send(
        self, claims: ChatClaims, client_message_id: str, complaints: list[dict]
    ) -> None: ...


class NestComplaintSender:
    """Teruskan keluhan ke Nest; tenant dan meja diambil Nest dari token sesi.

    `clientMessageId` menjadi kunci idempoten, sehingga coba ulang atau giliran yang
    diulang pelanggan tidak menggandakan notifikasi di layar kasir.
    """

    def __init__(self, client: httpx.AsyncClient, service_token: str, retries: int = 1):
        self.client = client
        self.service_token = service_token
        self.retries = retries

    async def send(
        self, claims: ChatClaims, client_message_id: str, complaints: list[dict]
    ) -> None:
        headers = {
            'X-Service-Token': self.service_token,
            'Authorization': f'Bearer {claims.token}',
        }
        body = {'clientMessageId': client_message_id, 'complaints': complaints}
        last_error = 'tidak dicoba'
        for _ in range(self.retries + 1):
            try:
                response = await self.client.post(COMPLAINTS_PATH, headers=headers, json=body)
            except httpx.TransportError as error:
                last_error = error.__class__.__name__
                continue
            if response.status_code < 300:
                return
            last_error = f'Nest {response.status_code}'
            if response.status_code < 500:
                break  # 4xx tidak akan berhasil bila diulang
        raise UpstreamError(last_error)


class NestRecommender:
    """Daftar rekomendasi dari Nest untuk tool chat (rencana-rekomendasi.md R3)."""

    def __init__(self, client: httpx.AsyncClient, service_token: str):
        self.client = client
        self.service_token = service_token

    async def fetch(self, claims: ChatClaims, surface: str, cart: list[str]) -> list[dict]:
        params = {'surface': surface}
        if cart:
            params['cart'] = ','.join(cart)
        response = await self.client.get(
            RECOMMENDATIONS_PATH,
            params=params,
            headers={
                'X-Service-Token': self.service_token,
                'Authorization': f'Bearer {claims.token}',
            },
            timeout=RECOMMENDATION_TIMEOUT_SECONDS,
        )
        if response.status_code != 200:
            raise UpstreamError(f'Nest {response.status_code}')
        try:
            return list(response.json()['data']['items'])
        except (ValueError, KeyError, TypeError) as error:
            raise UpstreamError('Rekomendasi Nest tidak sesuai kontrak') from error
