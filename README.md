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
- **Phase 3 - Provider and billing safety: implemented.** The backend includes the OpenRouter free-endpoint adapter, a database-backed `BudgetGuard`/gateway, an append-only usage ledger, reservation recovery, and operator reconciliation. Provider calls are not exposed as an HTTP route yet.
- **Phases 4-7 - Not implemented.** The nine agents, worker and FFmpeg pipeline, React dashboard, and end-to-end release verification remain future work.

## Billing and provider safety

The `.env.example` values are configuration defaults, not billing enforcement. Phase 3 only permits a concrete OpenRouter model when every active endpoint's reported prices are exactly zero. The configured model must be pinned in `OPENROUTER_MODEL`; it is intentionally blank by default. The `openrouter/free` router alias is rejected because its selected model may be billed. Before each completion, the adapter fetches endpoint pricing evidence, selects only verified endpoint tags, and disables provider fallback.

The database-backed `BudgetGuard` checks request, token, project, spend, concurrency, and cooldown limits before dispatch. It fails closed when pricing evidence or accounting state is unavailable. Ambiguous timeouts and anomalous provider responses leave a reservation for reconciliation and open the global circuit breaker. Definitive provider 4xx rejections release the reservation but remain in request counters; 429 responses apply a bounded cooldown without opening the circuit. Only safe pre-send connection failures may be retried. The gateway is available through `get_llm_gateway`; provider adapters are not exposed to routes or agents.

OpenRouter's [usage-accounting documentation](https://openrouter.ai/docs/cookbook/administration/usage-accounting) describes the response `usage.cost` value in credits (checked 2026-12-04). This implementation does not assume a credit-to-USD conversion: a nonzero reported cost is recorded as raw evidence, treated as unexpected, and blocks further calls until an operator reconciles the reservation using a verified USD amount. Exact-zero cost can be verified without a conversion. No paid completion request is used by the automated tests.

After applying migrations, initialize the singleton settings row before enabling LLM execution:

```powershell
Set-Location backend
alembic upgrade head
python -m app.services.budget_guard bootstrap
```

For unresolved reservations, record an operator decision using an audited adjustment. Enter a verified USD amount as `--cost-delta-usd`; do not copy the provider's raw credit value without verifying its USD equivalent:

```powershell
python -m app.services.budget_guard reconcile `
  --reservation-id 123 `
  --operator-id "Rayce" `
  --action CONFIRM_SETTLED `
  --cost-delta-usd 0.000002 `
  --cost-status UNEXPECTED_CHARGE `
  --token-delta 0 `
  --reason "Verified against the OpenRouter account usage page."
```

Replace `APP_SECRET_KEY` with a generated secret before using the application outside local development. Disabled-provider model IDs remain blank until verified against official provider documentation.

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

The local suite checks SQLite migration upgrade/downgrade, schema metadata consistency, audit triggers, provider routing, and budget accounting. PostgreSQL-specific migration, trigger, and global concurrency tests are in `backend/tests/test_postgres_migrations.py`; they run when `POSTGRES_TEST_DATABASE_URL` points to a disposable local `rayce_test` database. GitHub Actions starts an ephemeral PostgreSQL 16 service and sets this variable for the test job. Do not point it at a production or shared database: the tests upgrade and downgrade their target schema.

Automated tests use the deterministic mock provider and HTTP transport; they do not make live AI-provider calls. PostgreSQL CI validates migration and database behavior; it does not connect to Neon.

## Local hardware profile

The target local profile is 8 GB RAM. Do not add Docker, Redis, or local LLM workloads to the application runtime. Keep media operations bounded: use FFmpeg/FFprobe for media streams and Pillow for image operations rather than loading complete video assets into Python memory. Phase 2 does not implement these processing paths or install FFmpeg.
