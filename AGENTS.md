# AGENTS.md

## Work Guide — `dicoding-capstone-ai`

This service uses Python 3.12+, FastAPI, Pydantic v2, `uv`, `ruff`, and `pytest`. It is structured as a **Modular Monolith** so multiple AI capabilities (`chatbot`, `sentiment`, and future modules like `recommendation` or `forecast`) can run together in one process during MVP/capstone, while remaining trivial to extract into separate microservices later.

---

### 1. Modular Monolith Architecture Rules

```text
app/
├── main.py          # Thin composition root (~80 lines): CORS, aggregate /health, lifespan, router mounts
├── core/            # Thin technical shared kernel ONLY (no business logic)
│   ├── artifacts.py # Generic model artifact fetch (S3/local) + SHA-256 verification
│   ├── config.py
│   ├── logging.py
│   └── security.py
├── chatbot/         # Self-contained vertical domain module
│   ├── __init__.py  # Public API exported to composition root
│   ├── config.py
│   ├── runtime.py
│   ├── router.py
│   ├── standalone.py
│   ├── intent_features.py  # Picklable intent features (S3 artifacts import this path)
│   └── ...
└── sentiment/       # Self-contained vertical domain module
    ├── __init__.py  # Public API exported to composition root
    ├── config.py
    ├── features.py  # Picklable ML feature definitions (never move lightly; S3 artifacts import this path)
    ├── loader.py
    ├── service.py
    ├── router.py
    ├── schemas.py
    └── standalone.py
```

**Strict import boundaries (enforced automatically by `tests/test_architecture.py`):**
- A domain module (`app/<module>/`) may **only** import from itself (`app.<module>.*`) and `app.core.*`.
- Cross-module imports between domain modules (e.g., `app.chatbot` importing `app.sentiment` or vice versa) are **forbidden**.
- Domain modules must **never** import `app.main`.
- `app/core/` must **never** import any domain module or `app.main`, and must stay free of business/domain logic.

---

### 2. Adding a New AI Module (e.g., `recommendation`, `forecast`)

Every new capability must follow the same vertical slice pattern:
1. Create `app/<module>/` with:
   - `config.py` (`BaseSettings` with module-prefixed env vars)
   - `schemas.py` (Pydantic request/response contracts)
   - `service.py` or `runtime.py` (`startup()` / `shutdown()` / `health()`)
   - `router.py` (`create_<module>_router(...)` mounted under `/v1/internal/<module>` or versioned public path)
   - `standalone.py` (`create_<module>_app()` + `app = create_<module>_app()` so the module can run standalone via `uvicorn app.<module>.standalone:app`)
   - `__init__.py` exporting only the public integration surface
2. Register the module's runtime lifecycle and router in `app/main.py` (keep `app/main.py` thin; never add business logic there).
3. Add module-specific Python dependencies under `[project.optional-dependencies]` in `pyproject.toml` (both `<module> = [...]` and `all = [...]`), then regenerate `uv.lock`.
4. Add unit/integration tests under `tests/<module>/` and confirm `tests/test_architecture.py` passes.

---

### 3. Dependencies & Docker Extraction

- `pyproject.toml` keeps `dependencies` minimal (`fastapi`, `pydantic`, `pydantic-settings`, `uvicorn[standard]`).
- Module-specific libraries live in `[project.optional-dependencies]` (`chatbot`, `sentiment`, `all`).
- `Dockerfile` uses `ARG MODULE_EXTRAS=all` (`uv sync --frozen --no-install-project --extra ${MODULE_EXTRAS}`).
- Whenever `pyproject.toml` changes, regenerate `uv.lock` before building Docker images.
- Extracting a module to its own container requires zero code changes: build with `--build-arg MODULE_EXTRAS=<module>` and run `uvicorn app.<module>.standalone:app`.

---

### 4. Security, Privacy, & Reliability

- **Internal Auth**: Verify `X-Service-Token` using `app.core.security.safe_token_equal` (constant-time SHA-256 comparison). Never expose internal AI endpoints directly to browsers.
- **No PII in Logs**: Use `app.core.logging.configure_json_logger`. Never log customer chat messages, review comments, phone numbers, or service tokens — log only IDs, labels, counts, confidence, model version, latency, and status.
- **Non-blocking Event Loop**: Run CPU-bound ML inference (`scikit-learn`, `joblib`, etc.) inside `anyio.to_thread.run_sync` so async SSE streams (chatbot) are never blocked.
- **Graceful Degradation**: A failure in one module during startup (e.g., S3 unreachable for sentiment model) must **not** crash the monolith process. Report readiness per module in `/health` and return `503` on the affected module's endpoints.
- **ML Artifact Stability**: Keep custom `FunctionTransformer` callables in an importable module (`app/sentiment/features.py`), pin compatible library ranges, and verify `sha256` + `feature_schema_version` before `joblib.load`.

---

### 5. Coding Style & Verification Gate

- Follow `pyproject.toml` Ruff rules (`line-length = 100`, single quotes, `select = ["E", "F", "I", "B", "UP"]`).
- Before finishing any change, run:
  ```bash
  .venv/bin/ruff check .
  .venv/bin/ruff format --check .
  .venv/bin/python evals/check_scenarios.py
  .venv/bin/pytest -q
  ```
