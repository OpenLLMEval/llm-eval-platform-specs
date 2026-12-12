# LLM Evaluation Platform — Backend Service

FastAPI + SQLAlchemy (async) + Alembic backend for the LLM evaluation
platform. This module currently provides the service scaffold, the
golden-dataset persistence model (datasets and their entries), the
repository (DAO) layer, the dataset ingestion API (file upload
with per-entry validation), the dataset/entry CRUD management
API, and the execution stage: a pluggable adapter interface, the
evaluation orchestrator that runs an adapter over a stored dataset,
and recorded execution runs consumed by downstream stages (the
metrics engine and results store).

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
| `LLM_EVAL_API_KEY`      | *(none — required)*                                              | API key for protected endpoints (all mutating endpoints and the execution-run reads); must be non-blank when set |
| `LLM_EVAL_ALLOW_UNAUTHENTICATED` | `false`                                               | Explicitly opt out of authentication (local development only) |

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

## Golden dataset ingestion

`POST /datasets/upload` accepts a golden dataset file as a multipart
upload (plus optional `name` and `description` form fields; `name`
defaults to the uploaded file's stem). Two file formats are supported:

- **JSON** — a top-level array of entry objects.
- **CSV** — a header row followed by one row per entry. The JSON-typed
  fields (`retrieved_context`, `evaluation_criteria`) hold JSON text in
  their cells; empty cells are treated as absent fields.

Each entry is validated against the entry contract
(`user_query` required; `retrieved_context` must be a JSON array;
`expected_answer` an optional string; `evaluation_criteria` a JSON
object). Valid uploads persist every entry and return `201` with the
created dataset and its entries. Unparseable files (bad JSON, missing
CSV header, unknown extension) return `400`. Invalid entries return
`422` with **every** invalid entry reported in one response, each error
naming the entry position (0-based, matching the stored `position`)
and the offending field:

```json
{
  "detail": {
    "message": "dataset entries failed validation",
    "errors": [
      {"entry": 1, "field": "user_query", "message": "required field is missing"}
    ]
  }
}
```

A dataset name that already exists returns `409`. The optional
`description` form field is capped at 4096 characters; longer
descriptions are rejected with `400`.

## Dataset and entry CRUD

Stored datasets and their entries can be read, updated, and deleted
through the management API. Creation happens through the ingestion
endpoint above. All read endpoints return the entry contract fields
documented below; datasets are represented with their entries.

- `GET /datasets` — list datasets (ordered by creation time), with
  their entries. Paginated with `limit` (default 100, max 1000) and
  `offset` query parameters.
- `GET /datasets/{id}` — return one dataset with its entries.
  Unknown ids return `404`.
- `PATCH /datasets/{id}` — partially update a dataset. Only fields
  present in the JSON payload are changed: `name` follows the same
  rules as ingestion (non-empty after stripping, at most 255
  characters, unique) and may be omitted or sent as `null` to keep
  the current name; invalid names return `400` with the same string
  error shape as the upload endpoint. `description` may be set to
  `null` to clear it and is capped at 4096 characters (longer values
  return `422`). Renaming to an existing name returns `409`;
  unknown ids return `404`.
- `DELETE /datasets/{id}` — delete a dataset and all of its entries
  (`204`). Unknown ids return `404`, and deleted datasets return
  `404` on subsequent access.
- `GET /datasets/{id}/entries` — list a dataset's entries in
  insertion order, with the same `limit`/`offset` pagination.
- `GET /datasets/{id}/entries/{entry_id}` — return one entry.
  Returns `404` when the dataset or entry is unknown, or when the
  entry belongs to a different dataset.
- `PUT /datasets/{id}/entries/{entry_id}` — replace an entry's
  content. The request body is a typed schema mirroring the entry
  contract; the full entry payload is required and validated with the
  same rules as ingestion; invalid payloads return `422` with the
  same error shape as the upload endpoint (each error naming the
  entry's position and the offending field). The entry's position
  within the dataset is preserved.
- `DELETE /datasets/{id}/entries/{entry_id}` — delete one entry
  (`204`) while leaving the dataset and the remaining entries in
  place. The positions of the remaining entries are left unchanged,
  so dataset ordering stays stable. Unknown ids return `404`, and a
  deleted entry returns `404` on subsequent access.

### Authentication

Authentication fails closed. The service refuses to start unless
`LLM_EVAL_API_KEY` is configured: mutating dataset endpoints
(`POST /datasets/upload`, `PATCH`/`PUT`/`DELETE` on datasets and
entries), `POST /execution-runs`, and the execution-run read
endpoints (`GET /execution-runs`, `GET /execution-runs/{id}`) —
which expose captured prompts, responses, and adapter
configuration — require that key in the `X-API-Key` header,
and requests without a matching key are rejected with `401`. Blank
or whitespace-only keys are rejected as invalid configuration at
startup.

To run without authentication (local development only), explicitly
opt in with `LLM_EVAL_ALLOW_UNAUTHENTICATED=true`.

### Upload limits

To protect the service from oversized payloads, uploads are capped:
files larger than 10 MiB are rejected with `413`, and dataset files
with more than 10,000 entries are rejected with `400`.

## Execution: adapters and the orchestrator

Executing the application under test is decoupled from the dataset
store through a **pluggable execution adapter** interface. An adapter
knows how to invoke the target LLM application for a single dataset
entry and report the exact prompt sent, the response received, and
execution metadata. The orchestration layer runs a configured adapter
over every entry of a stored golden dataset and records a **complete
execution run** — which dataset, which adapter and configuration, the
run timestamp, and one capture per entry (prompt, response, latency
in milliseconds, and token usage when the adapter reports it). An
adapter invocation that fails is recorded as a capture carrying a
generic error marker (the detailed message goes to the service log),
so a recorded run is always complete.

Adapter configuration is adapter-specific and may carry provider
credentials, so before a run is recorded every configuration value
outside the keys the adapter declares safe (`StubAdapter`:
`response_prefix`) is redacted to `<redacted>` — both at rest and in
API responses.

The platform ships a deterministic **stub adapter** (registered as
`stub`), which makes the full pipeline testable without a live LLM
provider. Adding a new adapter requires no changes to the
orchestrator: implement the `ExecutionAdapter` interface, give the
instance a unique `name`, and register it in
`llm_eval.adapters._BUILTIN_ADAPTERS`.

### Execution API

- `GET /execution-runs/adapters` — list the names of the registered
  execution adapters.
- `POST /execution-runs` — execute a stored dataset with a configured
  adapter. The request body carries `dataset_id`, `adapter` (a
  registered adapter name), and an optional adapter-specific
  `adapter_config` mapping (for the stub adapter, `response_prefix`).
  The response is the recorded run with all of its per-entry
  captures. Unknown adapters return `400`; invalid adapter
  configuration returns `400`; unknown datasets return `404`.
  Requires the `X-API-Key` header.
- `GET /execution-runs` — list recorded runs (with their captures),
  paginated with `limit` and `offset`. Requires the `X-API-Key`
  header.
- `GET /execution-runs/{id}` — return one recorded run with its
  captures. Unknown ids return `404`. Recorded runs are evaluation
  history: they stay readable even after the dataset they reference
  is deleted (the dataset is identified by its id and the name
  snapshot recorded on the run). Requires the `X-API-Key` header.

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
│   ├── adapters.py        # Pluggable execution adapters (stub adapter)
│   ├── ingestion.py       # Dataset file parsing and entry validation
│   ├── models.py          # Dataset, entry, and execution-run ORM models
│   ├── schemas.py         # Pydantic payload schemas
│   ├── repositories.py    # Dataset / entry / execution-run DAO layer
│   ├── orchestrator.py    # Executes a dataset via an adapter, records the run
│   └── main.py            # FastAPI app factory and endpoints
└── tests/
```

## Dataset entry contract

Each dataset entry follows the spec's dataset structure and is consumed
by the execution adapter, metrics engine, and results store:

- `user_query` (required) — the user's question or prompt
- `retrieved_context` — retrieved context / source documents (JSON array)
- `expected_answer` (optional) — reference answer
- `evaluation_criteria` — criteria applied during evaluation (JSON object)
