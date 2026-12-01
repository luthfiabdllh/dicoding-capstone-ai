"""Penyimpanan sesi percakapan (kontrak-chatbot.md 5.5).

`PostgresSessionStore` (app/db.py) dipakai di produksi. `InMemorySessionStore`
dipakai tes, runner evaluasi, dan pengembangan lokal tanpa database; keduanya
mengikuti antarmuka `SessionStore` yang sama.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Protocol

from app.chatbot.auth import ChatClaims
from app.chatbot.intent import IntentResult

_PHONE = re.compile(r'(?<!\d)(\+?\d[\d\s-]{7,}\d)(?!\d)')
# Giliran `pending` lebih tua dari ini dianggap terputus (container mati di tengah giliran).
STALE_TURN_SECONDS = 120


def mask_personal_data(text: str) -> str:
    """Nomor telepon disamarkan sebelum disimpan (kontrak 5.5)."""
    return _PHONE.sub(lambda match: match.group(0)[:3] + '****', text)


class StoreError(Exception):
    """Penyimpanan tidak bisa diakses."""


@dataclass
class SessionState:
    """Potret sesi untuk satu giliran. Agen menambah riwayat dan menandai tawaran
    tambahan di sini; perubahan disimpan lewat `SessionStore.finish_turn`."""

    session_id: str
    tenant_id: str
    table_id: str
    history: list[dict] = field(default_factory=list)
    upsell_done: bool = False
    message_count: int = 0
    complaints_reported: int = 0

    def remember(self, user_text: str, assistant_text: str, cards: list[dict]) -> None:
        self.history.append({'role': 'user', 'content': mask_personal_data(user_text), 'cards': []})
        self.history.append(
            {'role': 'assistant', 'content': mask_personal_data(assistant_text), 'cards': cards}
        )

    def llm_history(self, turns: int) -> list[dict]:
        """Riwayat untuk model: beberapa giliran terakhir, kartu dicatat sebagai teks."""
        messages = []
        for entry in self.history[-2 * turns :]:
            content = entry['content']
            if entry['cards']:
                # Model tidak melihat kartu yang dirender; catat id-nya agar konteks tetap utuh.
                shown = '; '.join(
                    f'{card["judul"]}: {", ".join(card["menuItemIds"])}' for card in entry['cards']
                )
                content = f'{content}\n[kartu menu ditampilkan: {shown}]'.strip()
            messages.append({'role': entry['role'], 'content': content})
        return messages


@dataclass
class TurnRecord:
    client_message_id: str
    status: str  # completed | aborted | failed
    events: list[dict]
    session: SessionState
    tools: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_estimate: float = 0.0
    latency_ms: int = 0
    first_text_ms: int | None = None

    @property
    def reply(self) -> dict | None:
        """Balasan asisten; hanya ada bila giliran selesai."""
        if self.status != 'completed' or not self.session.history:
            return None
        return self.session.history[-1]


@dataclass(frozen=True)
class IntentReview:
    """Contoh untuk antrean validasi tim DS; teks disamarkan saat disimpan."""

    previous: str
    message: str
    reason: str  # sulit | acak
    daily_limit: int


class SessionStore(Protocol):
    async def load(self, claims: ChatClaims, history_turns: int) -> SessionState: ...

    async def replay(self, claims: ChatClaims, client_message_id: str) -> list[dict] | None: ...

    async def begin_turn(
        self, claims: ChatClaims, client_message_id: str, text: str, *, quick_reply: bool = False
    ) -> bool:
        """Catat pesan pelanggan sebagai `pending`. False bila giliran lain masih berjalan."""
        ...

    async def finish_turn(self, claims: ChatClaims, record: TurnRecord) -> None: ...

    async def history(self, claims: ChatClaims) -> list[dict]: ...

    async def purge(self, retention_days: int) -> int: ...

    async def set_intent(
        self,
        claims: ChatClaims,
        client_message_id: str,
        result: IntentResult,
        review: IntentReview | None = None,
    ) -> None:
        """Simpan label pada pesan pelanggan; `review` dimasukkan ke antrean contoh."""
        ...

    async def purge_reviews(self, retention_days: int) -> int: ...


@dataclass
class _Turn:
    text: str
    status: str
    started: float
    events: list[dict] = field(default_factory=list)
    intent: IntentResult | None = None


@dataclass
class _MemorySession:
    history: list[dict] = field(default_factory=list)
    upsell_done: bool = False
    complaints_reported: int = 0
    turns: dict[str, _Turn] = field(default_factory=dict)
    created: float = field(default_factory=time.time)


class InMemorySessionStore:
    def __init__(self) -> None:
        self._sessions: dict[tuple[str, str, str], _MemorySession] = {}
        self.reviews: list[tuple[str, IntentResult, IntentReview, float]] = []

    def _get(self, claims: ChatClaims) -> _MemorySession:
        # Kunci memuat tenant dan meja dari token, sehingga sesi tenant lain tidak terbaca.
        key = (claims.tenant_id, claims.table_id, claims.session_id)
        return self._sessions.setdefault(key, _MemorySession())

    async def load(self, claims: ChatClaims, history_turns: int) -> SessionState:
        stored = self._get(claims)
        return SessionState(
            claims.session_id,
            claims.tenant_id,
            claims.table_id,
            history=[dict(entry) for entry in stored.history[-2 * history_turns :]],
            upsell_done=stored.upsell_done,
            message_count=len(stored.turns),
            complaints_reported=stored.complaints_reported,
        )

    async def replay(self, claims: ChatClaims, client_message_id: str) -> list[dict] | None:
        turn = self._get(claims).turns.get(client_message_id)
        return turn.events if turn and turn.status == 'completed' else None

    async def begin_turn(
        self, claims: ChatClaims, client_message_id: str, text: str, *, quick_reply: bool = False
    ) -> bool:
        # Penyimpanan memori hanya untuk pengembangan; metrik dasbor butuh Postgres.
        stored = self._get(claims)
        now = time.time()
        for turn in stored.turns.values():
            if turn.status == 'pending' and now - turn.started > STALE_TURN_SECONDS:
                turn.status = 'aborted'
        if any(turn.status == 'pending' for turn in stored.turns.values()):
            return False
        existing = stored.turns.get(client_message_id)
        if existing and existing.status == 'completed':
            return False
        stored.turns[client_message_id] = _Turn(mask_personal_data(text), 'pending', now)
        return True

    async def finish_turn(self, claims: ChatClaims, record: TurnRecord) -> None:
        stored = self._get(claims)
        turn = stored.turns.get(record.client_message_id)
        if not turn or turn.status != 'pending':
            return
        turn.status = record.status
        reply = record.reply
        if reply is None:
            return
        turn.events = record.events
        stored.history.append({'role': 'user', 'content': turn.text, 'cards': []})
        stored.history.append(dict(reply))
        stored.upsell_done = record.session.upsell_done
        stored.complaints_reported = record.session.complaints_reported

    async def history(self, claims: ChatClaims) -> list[dict]:
        return [dict(entry) for entry in self._get(claims).history]

    async def purge(self, retention_days: int) -> int:
        limit = time.time() - retention_days * 86400
        old = [key for key, session in self._sessions.items() if session.created < limit]
        for key in old:
            del self._sessions[key]
        return len(old)

    async def set_intent(
        self,
        claims: ChatClaims,
        client_message_id: str,
        result: IntentResult,
        review: IntentReview | None = None,
    ) -> None:
        turn = self._get(claims).turns.get(client_message_id)
        if turn is None:
            return
        turn.intent = result
        today = sum(
            tenant == claims.tenant_id and time.time() - created < 86400
            for tenant, _, _, created in self.reviews
        )
        if review is not None and today < review.daily_limit:
            masked = IntentReview(
                mask_personal_data(review.previous),
                mask_personal_data(review.message),
                review.reason,
                review.daily_limit,
            )
            self.reviews.append((claims.tenant_id, result, masked, time.time()))

    async def purge_reviews(self, retention_days: int) -> int:
        limit = time.time() - retention_days * 86400
        kept = [entry for entry in self.reviews if entry[3] >= limit]
        removed, self.reviews = len(self.reviews) - len(kept), kept
        return removed
