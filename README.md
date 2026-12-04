# Rayce Media OS

Rayce Media OS is a local-first system planned for producing campaign media. Campaign management and TikTok publishing are human-operated; integrations for either are not implemented.

## Architecture

The target architecture keeps the API, agents, providers, persistence, worker, media processing, and dashboard as separate layers:

```text
rayce-media-os/
  backend/
    app/
      main.py
      config.py
      db/
        session.py
        models.py
      api/
      agents/
      providers/
        llm/
        image/
        storage/
      services/
      worker/
    alembic/
    tests/
  frontend/
    src/
      api/
      components/
      pages/
  data/       (local, gitignored)
  output/     (local, gitignored)
```

Responsibilities are intended to remain bounded:

- FastAPI and Pydantic Settings provide the API and configuration boundary.
- SQLAlchemy 2.x, Neon PostgreSQL, and Alembic provide persistent storage and migrations.
- Nine agents handle distinct campaign, research, creative, script, visual, editing, compliance, copy, and performance tasks.
- LLM, image, and storage adapters isolate external providers and local implementations.
- A database-backed worker owns durable job execution.
- A React, TypeScript, and Vite dashboard provides the user interface.
- FFmpeg/FFprobe and Pillow are the planned media-processing tools.

The architecture diagram is a target, not a claim that every listed module exists.

## Phase status

- **Phase 1 - Repository foundation: complete.** Configuration hygiene, dependency conventions, and foundation tests are in place.
- **Phase 2 - Backend foundation: complete.** FastAPI application factory, validated settings and log redaction, SQLAlchemy session setup, a three-table baseline schema (`users_settings`, `campaigns`, `content_projects`), Alembic migration, minimal `/health` liveness, and SQLite/PostgreSQL migration tests are included.
- **Phases 3-7 - Not implemented.** Provider adapters and runtime `BudgetGuard`, nine agents, the worker and FFmpeg pipeline, the React dashboard, and end-to-end release verification remain future work.

## Billing and provider safety

The `.env.example` values are configuration defaults, not billing enforcement. Paid APIs and paid fallback default to disabled, spend caps default to `0.00`, and OpenRouter's free router is selected by default. Phase 2 makes no provider calls and does not implement a provider adapter or runtime budget guard.

Phase 3 must determine free-provider eligibility in trusted adapter code, enforce budgets server-side, fail closed when limits cannot be checked, and never silently fall back to a paid provider. Environment labels alone are not a security boundary. Disabled-provider model IDs remain blank until verified against official provider documentation. Replace `APP_SECRET_KEY` with a generated secret before using the application outside local development.

## Development setup

Use Python 3.13:

```powershell
py -3.13 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
Set-Location backend
.\.venv\Scripts\pytest.exe -v
```

To run the API from `backend/`, configure a root `.env` with a Neon PostgreSQL URL and run:

```powershell
uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000
```

Both `GET /health` and `GET /api/v1/health` are liveness endpoints and return only `{"status":"ok"}`. Database readiness is not exposed through these public endpoints.

## Migration validation

The local suite checks SQLite migration upgrade/downgrade and schema metadata consistency. PostgreSQL-specific migration coverage is in `backend/tests/test_postgres_migrations.py`; it runs when `POSTGRES_TEST_DATABASE_URL` points to a disposable PostgreSQL test database. GitHub Actions starts an ephemeral PostgreSQL 16 service and sets this variable for the test job. Do not point it at a production or shared database: the test upgrades and downgrades its target schema.

Phase 2 does not make live AI-provider calls. PostgreSQL CI validates migration behavior; it does not connect to Neon.

## Local hardware profile

The target local profile is 8 GB RAM. Do not add Docker, Redis, or local LLM workloads to the application runtime. Keep media operations bounded: use FFmpeg/FFprobe for media streams and Pillow for image operations rather than loading complete video assets into Python memory. Phase 2 does not implement these processing paths or install FFmpeg.
