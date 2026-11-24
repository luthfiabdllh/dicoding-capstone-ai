from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')

    # Saklar global; saklar per tenant ada di Nest (`chatbot_enabled`).
    chatbot_enabled: bool = True
    cors_origins: list[str] = Field(default_factory=lambda: ['http://www.tumbass.localhost:5173'])
    # Halaman menu QR berjalan di hostname tenant (qr_base_url), mis. banyubening.tumbass.my.id,
    # jadi daftar tetap tidak cukup. Kosong = hanya cors_origins.
    cors_origin_regex: str = ''

    # Nest
    nest_url: str = 'http://localhost:4050'
    chatbot_service_token: str = ''
    chat_session_public_key: str = ''
    nest_timeout_seconds: float = 5.0

    # Penyimpanan (kontrak 5.5). Kosong = di memori, hanya untuk lokal dan tes.
    database_url: str = ''
    retention_days: int = Field(default=30, ge=1)
    purge_interval_hours: float = Field(default=24.0, gt=0)

    # LLM: semua penyedia dipanggil lewat endpoint OpenAI-compatible.
    llm_provider: str = 'deepseek'
    llm_model: str = ''
    gemini_api_key: str = ''
    groq_api_key: str = ''
    deepseek_api_key: str = ''
    llm_timeout_seconds: float = 30.0
    # Coba ulang SDK (menunggu retry-after) untuk 429/5xx; naikkan hanya di tier dengan kuota kecil.
    llm_max_retries: int = Field(default=1, ge=0, le=10)
    # Model penalaran (deepseek-flash) menghitung token berpikir sebagai output; di 600
    # langkah setelah tool kadang habis untuk berpikir dan kosong (E05). Panjang balasan
    # tetap dibatasi aturan gaya di prompt.
    max_output_tokens: int = 2000
    # Harga USD per 1 juta token untuk kolom cost_estimate; cek halaman harga penyedia.
    llm_price_input_per_mtok: float = 0.0
    llm_price_output_per_mtok: float = 0.0

    # Batas penggunaan (kontrak-chatbot.md 5.4); batas per IP ditegakkan proxy Nest.
    max_messages_per_session: int = 40
    max_message_length: int = 500
    max_tool_steps: int = 6
    history_turns: int = 10

    def api_key_for(self, provider: str) -> str:
        return {
            'gemini': self.gemini_api_key,
            'groq': self.groq_api_key,
            'deepseek': self.deepseek_api_key,
        }.get(provider, '')

    @field_validator('chat_session_public_key')
    @classmethod
    def expand_pem_newlines(cls, value: str) -> str:
        # PEM dari environment sering ditulis satu baris dengan `\n` literal.
        return value.replace('\\n', '\n').strip()


@lru_cache
def get_settings() -> Settings:
    return Settings()
