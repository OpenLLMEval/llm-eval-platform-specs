# LLM Evaluation Platform — Backend Service

FastAPI + SQLAlchemy (async) + Alembic backend for the LLM evaluation
platform. This module currently provides the service scaffold, the
golden-dataset persistence model (datasets and their entries), and the
repository (DAO) layer used by downstream consumers (dataset ingestion,
CRUD APIs, and the execution orchestrator).

## Requirements

- Python 3.11+
- PostgreSQL (for deployment; tests run against in-memory SQLite)

## Setup

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Configuration

Configuration is read from environment variables prefixed with
`LLM_EVAL_` (an optional `.env` file in the working directory is also
honoured):

| Variable                | Default                                                          | Purpose            |
| ----------------------- | ---------------------------------------------------------------- | ------------------ |
| `LLM_EVAL_DATABASE_URL` | `postgresql+asyncpg://postgres:postgres@localhost:5432/llm_eval` | Database URL       |
| `LLM_EVAL_APP_NAME`     | `LLM Evaluation Platform`                                        | Service name       |
| `LLM_EVAL_DEBUG`        | `false`                                                          | Debug mode         |

## Database migrations

Create the database (if needed), point `LLM_EVAL_DATABASE_URL` at it,
then apply migrations:

```bash
export LLM_EVAL_DATABASE_URL="postgresql+asyncpg://user:pass@localhost:5432/llm_eval"
alembic upgrade head
```

The `sqlalchemy.url` fallback in `alembic.ini` matches the default
above; the environment variable always takes priority.

## Running the service

```bash
export LLM_EVAL_DATABASE_URL="postgresql+asyncpg://user:pass@localhost:5432/llm_eval"
uvicorn llm_eval.main:app --host 0.0.0.0 --port 8000
```

Interactive API docs are served at `http://localhost:8000/docs`.

## Health check

`GET /health` returns `200` with `{"status": "ok", "database":
"connected"}` when the database is reachable and `503` with a degraded
payload otherwise.

## Running the tests

```bash
cd backend
pip install -e ".[dev]"
python -m pytest
```

The test suite runs against in-memory SQLite (via `aiosqlite`), so no
PostgreSQL instance is required. Migration tests apply the Alembic
revisions to a fresh SQLite database to verify they run cleanly.

## Project layout

```
backend/
├── alembic/               # Migration environment and versions
├── alembic.ini
├── src/llm_eval/
│   ├── config.py          # Environment-driven settings
│   ├── db.py              # Async engine / session management
│   ├── models.py          # Dataset and DatasetEntry ORM models
│   ├── schemas.py         # Pydantic payload schemas
│   ├── repositories.py    # Dataset / dataset entry DAO layer
│   └── main.py            # FastAPI app factory and /health
└── tests/
```

## Dataset entry contract

Each dataset entry follows the spec's dataset structure and is consumed
by the execution adapter, metrics engine, and results store:

- `user_query` (required) — the user's question or prompt
- `retrieved_context` — retrieved context / source documents (JSON array)
- `expected_answer` (optional) — reference answer
- `evaluation_criteria` — criteria applied during evaluation (JSON object)
