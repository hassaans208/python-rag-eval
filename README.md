# python-rag-eval

An async evaluation harness for the [`laravel-rag-ollama`](../laravel-rag-ollama) `/api/ask` endpoint, plus a small FastAPI wrapper that exposes the same harness over HTTP. Built with Python 3.12, `uv`, Pydantic, and `httpx`.

## What it does

```mermaid
flowchart LR
    G[golden.json] --> R[run_eval]
    R -->|asyncio.Semaphore-bounded| C[httpx.AsyncClient]
    C -->|POST /api/ask per case, concurrently| A[laravel-rag-ollama]
    A --> V[Pydantic: AskResponse]
    V --> M[metrics: hit_rate_at_5,\npass_rate, p50/p95 latency]
    M --> S[Summary table]
```

- Reads a golden question set (`fixtures/golden.json`), matching the schema used by `laravel-rag-ollama`'s own `tests/evals/golden.json`.
- Calls `/api/ask` for every case concurrently, bounded by an `asyncio.Semaphore` (`--concurrency`, default 5) so a large golden set doesn't hammer the target API.
- Validates every response against a Pydantic `AskResponse` model — a malformed response is a hard failure, not a silently-ignored `None`.
- Scores **hit rate@5** (did retrieval surface the expected source document) and **grounded pass rate** (did the answer contain an expected keyword, or correctly fall back when unanswerable), plus **p50/p95 latency**.

## Quickstart

### CLI

```bash
uv sync
cp .env.example .env   # point RAG_API_URL at a running laravel-rag-ollama
uv run rag-eval --golden fixtures/golden.json --base-url http://localhost:8000
```

> The fixtures in `fixtures/golden.json` mirror the "Nimbus Cloud" sample docs from `laravel-rag-ollama`'s own eval set. Run `php artisan rag:eval` there first (it ingests those fixtures) before pointing this harness at it, or ingest matching documents yourself.

Exits non-zero if the pass rate is below 100%, so it can gate CI.

### FastAPI wrapper + Docker

```bash
cp .env.example .env
docker compose up --build
```

```bash
curl -X POST http://localhost:8080/eval/run \
  -H "X-API-Key: ${EVAL_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "golden": {"cases": [{"id": 1, "question": "How much does the Starter plan cost?", "expected_doc_title": "Nimbus Cloud Pricing Plans", "expected_keywords": ["19"], "should_find": true}]},
    "base_url": "http://host.docker.internal:8000"
  }'
```

Returns the same `Summary` shape as the CLI, as JSON. `GET /health` is unauthenticated; `POST /eval/run` requires the `X-API-Key` header to match `EVAL_API_KEY`.

## Design decisions

- **`httpx.AsyncClient` + `asyncio.Semaphore`, not a thread pool.** The workload is I/O-bound (waiting on HTTP + LLM latency), so cooperative concurrency with a semaphore cap gives predictable, bounded load on the target API without the overhead of threads or processes.
- **Pydantic validates both ends.** `GoldenCase`/`GoldenSet` validate the input eval file; `AskResponse`/`Citation` validate the live API's output. A field renamed or dropped on either side fails loudly instead of producing a `KeyError` deep in scoring logic.
- **A dependency-injectable `httpx.AsyncClient`.** `run_eval(..., client=...)` accepts a pre-built client, so tests pass one backed by `httpx.MockTransport` instead of hitting the network — the same code path runs in tests and production.
- **Metrics are pure functions.** `percentile`, `hit_rate_at_5`, `pass_rate`, `latency_percentiles` take plain data in and return plain data out — no I/O, so they're exhaustively unit tested without mocking anything.
- **FastAPI wrapper is intentionally thin.** It exists to demonstrate FastAPI + Pydantic request/response validation and a simple API-key dependency, not to replace the CLI — `POST /eval/run` just calls the same `run_eval()` the CLI uses.

## Testing

```bash
uv run pytest
uv run ruff check .
```

Covers: text tokenization/keyword matching (`text.py`), the pure metrics functions (`percentile`, `hit_rate_at_5`, `pass_rate`, latency percentiles), the `httpx` client against a mocked transport (including a non-2xx response raising), the full `run_eval` pipeline (hit vs. pass scoring, unanswerable-case handling, HTTP-error-to-CaseResult conversion, and that the concurrency semaphore actually caps in-flight requests), and the FastAPI wrapper's auth dependency.

CI (`.github/workflows/tests.yml`) runs `ruff check` and the full `pytest` suite on every push/PR.
