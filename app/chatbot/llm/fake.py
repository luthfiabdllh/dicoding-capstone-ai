"""LLM tiruan berskrip untuk uji unit dan uji alur tanpa API key."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from app.chatbot.llm.base import LLMEvent, TextDelta, ToolCall, ToolCalls, ToolStarted, Usage


@dataclass
class Step:
    text: str = ''
    tool_calls: list[tuple[str, dict]] = field(default_factory=list)


class FakeLLM:
    model = 'fake'

    def __init__(self, steps: list[Step], json_reply: str = '{}'):
        self.steps = list(steps)
        self.json_reply = json_reply
        self.calls: list[list[dict]] = []

    async def stream(
        self, messages: list[dict], tools: list[dict], max_tokens: int
    ) -> AsyncIterator[LLMEvent]:
        self.calls.append([dict(message) for message in messages])
        step = self.steps.pop(0) if self.steps else Step(text='Baik.')
        for word in step.text.split(' ') if step.text else []:
            yield TextDelta(word + ' ')
        for name, _ in step.tool_calls:
            yield ToolStarted(name)
        if step.tool_calls:
            yield ToolCalls(
                [
                    ToolCall(
                        id=f'call_{len(self.calls)}_{index}',
                        name=name,
                        arguments=json.dumps(arguments),
                    )
                    for index, (name, arguments) in enumerate(step.tool_calls)
                ]
            )
        yield Usage(input_tokens=100, output_tokens=20)

    async def complete_json(self, messages: list[dict], max_tokens: int) -> tuple[str, Usage]:
        self.calls.append(messages)
        return self.json_reply, Usage(input_tokens=100, output_tokens=20)

    async def ping(self) -> dict:
        return {'status': 'up', 'latency_ms': 1, 'provider': 'fake', 'model': self.model}
