"""Penyimpanan sesi percakapan.

MVP awal menyimpan di memori proses (cukup untuk satu container dan runner
evaluasi). Kontrak bagian 5.5 menargetkan skema Postgres `chatbot` dengan masa
simpan 30 hari; implementasi itu menggantikan kelas ini dengan antarmuka yang sama.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from app.auth import ChatClaims

_PHONE = re.compile(r'(?<!\d)(\+?\d[\d\s-]{7,}\d)(?!\d)')


def mask_personal_data(text: str) -> str:
    """Nomor telepon disamarkan sebelum disimpan (kontrak 5.5)."""
    return _PHONE.sub(lambda match: match.group(0)[:3] + '****', text)


@dataclass
class SessionState:
    session_id: str
    tenant_id: str
    table_id: str
    history: list[dict] = field(default_factory=list)
    upsell_done: bool = False
    message_count: int = 0
    active_turn: bool = False
    completed_turns: dict[str, list[dict]] = field(default_factory=dict)
    updated_at: float = field(default_factory=time.time)

    def remember(self, user_text: str, assistant_text: str, cards: list[dict]) -> None:
        self.history.append({'role': 'user', 'content': mask_personal_data(user_text), 'cards': []})
        self.history.append(
            {'role': 'assistant', 'content': mask_personal_data(assistant_text), 'cards': cards}
        )
        self.updated_at = time.time()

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

    def remember_turn(self, client_message_id: str, events: list[dict]) -> None:
        self.completed_turns[client_message_id] = events
        # Cukup simpan beberapa giliran terakhir untuk retry yang wajar.
        while len(self.completed_turns) > 20:
            self.completed_turns.pop(next(iter(self.completed_turns)))


class InMemorySessionStore:
    def __init__(self) -> None:
        self._sessions: dict[tuple[str, str, str], SessionState] = {}

    def get(self, claims: ChatClaims) -> SessionState:
        # Kunci memuat tenant dan meja dari token, sehingga sesi tenant lain tidak terbaca.
        key = (claims.tenant_id, claims.table_id, claims.session_id)
        session = self._sessions.get(key)
        if not session:
            session = SessionState(claims.session_id, claims.tenant_id, claims.table_id)
            self._sessions[key] = session
        return session
