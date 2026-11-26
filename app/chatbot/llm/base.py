"""Lapisan tipis pembungkus LLM (PRD bagian 11).

Agen hanya bergantung pada `LLM`; mengganti model atau penyedia tidak mengubah logika lain.
Pesan memakai format chat OpenAI karena didukung Gemini maupun Groq.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolStarted:
    """Nama tool sudah diketahui walau argumennya masih mengalir; untuk status di UI."""

    name: str


@dataclass(frozen=True)
class ToolCalls:
    calls: list[ToolCall]


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int


LLMEvent = TextDelta | ToolStarted | ToolCalls | Usage


class LLMError(Exception):
    pass


class LLM(Protocol):
    model: str

    def stream(
        self, messages: list[dict], tools: list[dict], max_tokens: int
    ) -> AsyncIterator[LLMEvent]: ...

    async def complete_json(self, messages: list[dict], max_tokens: int) -> tuple[str, Usage]: ...

    async def ping(self) -> dict: ...
