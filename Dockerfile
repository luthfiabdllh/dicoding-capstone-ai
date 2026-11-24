FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_DEV=1

# Default `all` (monolith). Saat dipisah jadi service terpisah, ganti `--build-arg MODULE_EXTRAS=sentiment` atau `chatbot`.
ARG MODULE_EXTRAS=all

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --extra ${MODULE_EXTRAS}

COPY app ./app
# Migrasi skema `chatbot`: jalankan `alembic upgrade head` sebagai langkah rilis.
COPY alembic.ini ./
COPY migrations ./migrations

RUN useradd --create-home --uid 10001 appuser
USER appuser

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
