from __future__ import annotations

from collections.abc import AsyncIterator

import openai
from openai import AsyncOpenAI

from app.chatbot.llm.base import (
    LLMError,
    LLMEvent,
    TextDelta,
    ToolCall,
    ToolCalls,
    ToolStarted,
    Usage,
)

# Model bawaan hanya titik awal; periksa nama dan harga terbaru di halaman resmi saat uji.
PROVIDERS = {
    'gemini': {
        'base_url': 'https://generativelanguage.googleapis.com/v1beta/openai/',
        'default_model': 'gemini-2.5-flash',
    },
    'groq': {
        'base_url': 'https://api.groq.com/openai/v1',
        'default_model': 'openai/gpt-oss-120b',
    },
    'deepseek': {
        'base_url': 'https://api.deepseek.com',
        'default_model': 'deepseek-flash',
    },
}


class OpenAICompatibleLLM:
    def __init__(
        self,
        provider: str,
        api_key: str,
        model: str = '',
        timeout: float = 30.0,
        max_retries: int = 1,
    ):
        if provider not in PROVIDERS:
            raise ValueError(f'Penyedia LLM tidak dikenal: {provider}')
        if not api_key:
            raise ValueError(f'API key untuk {provider} belum diisi')
        config = PROVIDERS[provider]
        self.provider = provider
        self.model = model or config['default_model']
        self.client = AsyncOpenAI(
            api_key=api_key, base_url=config['base_url'], timeout=timeout, max_retries=max_retries
        )

    async def stream(
        self, messages: list[dict], tools: list[dict], max_tokens: int
    ) -> AsyncIterator[LLMEvent]:
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools or openai.NOT_GIVEN,
                max_tokens=max_tokens,
                temperature=0.2,
                stream=True,
                stream_options={'include_usage': True},
            )
            pending: dict[int, dict[str, str]] = {}
            async for chunk in response:
                if chunk.usage:
                    yield Usage(chunk.usage.prompt_tokens, chunk.usage.completion_tokens)
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    yield TextDelta(delta.content)
                # Argumen tool call datang terpotong per chunk; satukan per index.
                for call in delta.tool_calls or []:
                    entry = pending.setdefault(call.index, {'id': '', 'name': '', 'arguments': ''})
                    if call.id:
                        entry['id'] = call.id
                    if call.function and call.function.name:
                        if not entry['name']:
                            yield ToolStarted(call.function.name)
                        entry['name'] += call.function.name
                    if call.function and call.function.arguments:
                        entry['arguments'] += call.function.arguments
            if pending:
                yield ToolCalls(
                    [
                        ToolCall(
                            id=entry['id'] or f'call_{index}',
                            name=entry['name'],
                            arguments=entry['arguments'] or '{}',
                        )
                        for index, entry in sorted(pending.items())
                    ]
                )
        except openai.OpenAIError as error:
            status = getattr(error, 'status_code', '')
            raise LLMError(
                f'{self.provider}: {error.__class__.__name__} {status}'.strip()
            ) from error

    async def complete_json(self, messages: list[dict], max_tokens: int) -> tuple[str, Usage]:
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0,
                response_format={'type': 'json_object'},
            )
        except openai.OpenAIError as error:
            status = getattr(error, 'status_code', '')
            raise LLMError(
                f'{self.provider}: {error.__class__.__name__} {status}'.strip()
            ) from error
        usage = response.usage
        return response.choices[0].message.content or '{}', Usage(
            usage.prompt_tokens if usage else 0, usage.completion_tokens if usage else 0
        )

    async def ping(self) -> dict:
        import time

        started_at = time.perf_counter()
        try:
            await self.client.models.list()
            elapsed_ms = round((time.perf_counter() - started_at) * 1000)
            return {
                'status': 'up',
                'latency_ms': elapsed_ms,
                'provider': self.provider,
                'model': self.model,
            }
        except Exception as error:
            elapsed_ms = round((time.perf_counter() - started_at) * 1000)
            return {
                'status': 'down',
                'latency_ms': elapsed_ms,
                'provider': self.provider,
                'model': self.model,
                'error': str(error),
            }
