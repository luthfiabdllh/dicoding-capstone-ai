from __future__ import annotations

from app.config import Settings
from app.llm.base import LLM
from app.llm.fake import FakeLLM, Step
from app.llm.openai_compatible import OpenAICompatibleLLM


def create_llm(settings: Settings) -> LLM:
    if settings.llm_provider == 'fake':
        # Mode tiruan untuk pengembangan frontend sebelum API key tersedia.
        return _EchoFakeLLM()
    api_key = {'gemini': settings.gemini_api_key, 'groq': settings.groq_api_key}.get(
        settings.llm_provider, ''
    )
    return OpenAICompatibleLLM(
        settings.llm_provider,
        api_key,
        settings.llm_model,
        settings.llm_timeout_seconds,
        settings.llm_max_retries,
    )


class _EchoFakeLLM(FakeLLM):
    def __init__(self) -> None:
        super().__init__([])

    async def stream(self, messages, tools, max_tokens):
        self.steps = [Step(text='Ini mode tiruan chatbot. Model AI belum dihubungkan.')]
        async for item in super().stream(messages, tools, max_tokens):
            yield item
