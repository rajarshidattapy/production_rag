# API reference

The FastAPI schema is the source of truth while the service is running: `GET /openapi.json` and the interactive `GET /docs` UI. This page is the compact operational index.

## Authentication

When `RAG_API_KEY` is set, send `Authorization: Bearer <key>` to protected endpoints. A session cookie created by `/auth/register` or `/auth/login` is additionally required for account and chat endpoints. A session does not replace the bearer key when that key is configured. `/healthz` and the UI are public; `/readyz`, `/stats`, and `/metrics` require the key when configured.

## Service and observability

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/healthz` | Liveness; does not initialize heavy models. |
| GET | `/readyz` | Readiness checks PostgreSQL, configured Redis and Kafka, models, and the default vector backend. |
| GET | `/stats` | Pipeline and store statistics. |
| GET | `/metrics` | Prometheus-format application metrics. |
| GET | `/` | Browser UI. |
| GET | `/docs.html` | Documentation browser. |
| GET | `/documentation/{name}` | Read one public Markdown file from `docs/`. |

## Knowledge base

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/upload` | Upload a PDF for later asynchronous ingestion. |
| POST | `/ingest` | Ingest a server-side file or directory. |
| POST | `/ingest/async` | Queue ingestion; returns `202` and a job ID. |
| GET | `/ingest/jobs` | List the signed-in user's recent jobs. |
| GET | `/ingest/jobs/{job_id}` | Read a job's status and progress. |
| POST | `/ingest/jobs/{job_id}/cancel` | Request cancellation. |
| POST | `/ingest/jobs/{job_id}/retry` | Retry a failed or cancelled job. |
| POST | `/query` | Return an answer and citation previews. |
| POST | `/query/sql` | Generate and execute a restricted PostgreSQL SELECT; return SQL, columns, rows, and truncation status. |
| POST | `/query/stream` | Stream answer events as server-sent events. |
| GET | `/chunks/{chunk_id}` | Fetch the full passage behind a citation preview. |

`/query` and `/query/stream` accept a question plus optional retrieval controls: `top_k`, `use_hybrid`, `use_reranker`, and `self_heal`. Responses contain `answer` and `citations`; healed requests may also contain `healing` metadata. The API returns `X-Request-ID` on responses and usage headers where available.

A Celery publication error returns `503` and remains retryable in job history. If the broker accepted the original message, the worker can still complete it. Retrying an unconfirmed publication reuses the job ID.

`POST /query/sql` accepts `{"question": "How many sales?"}` and returns `sql`, `columns`, `rows` and `truncated`. It returns up to 100 rows, requires a configured API key, and does not use document citations, streaming, self-healing, or document owner permissions. SQL generation sends the configured schema and question to the LLM provider. When `RAG_REDACT_ANSWERS=true`, the API screens response text, including strings inside structured cells. See [security](security.md) before configuring database access.

With Kafka, `/ingest/async` returns `503` when the API can reject the submission. If the worker has already claimed it or the API cannot safely reject it, the response is `202` with a job ID. Kafka deliveries received after a `503` are skipped. Authorized callers can cancel a waiting or running job through any API replica that shares the PostgreSQL job database.

### Vector database selection

Send `X-RAG-Vector-Backend: chroma` or `X-RAG-Vector-Backend: pgvector` to `/stats`, `/ingest`, `/ingest/async`, `/query`, `/query/stream`, `/chats/{chat_id}/messages`, or `/chunks/{chunk_id}`. The header selects the database for that request. Omitting it uses the server default. Jobs remember their original selection during retries. Citations returned for an explicit selection include `vector_backend`; send that value in the header when opening a passage.

## Accounts and chats

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/auth/register` | Create an account and session. |
| POST | `/auth/login` | Create a session. |
| POST | `/auth/logout` | End the current session. |
| GET | `/auth/me` | Read the current account. |
| GET, POST | `/chats` | List or create chats. |
| POST | `/chats/import` | Import a chat idempotently by `import_id`. |
| GET, DELETE | `/chats/{chat_id}` | Read or delete a chat. |
| POST | `/chats/{chat_id}/files` | Attach uploaded files to a chat. |
| POST | `/chats/{chat_id}/messages` | Send a chat turn and receive an answer. |

## MCP

`/mcp` exposes the read-only MCP server when enabled. It provides knowledge-base search, question answering, passage/section lookup, document listing, and store information. See the generated MCP tool schema for exact inputs.

## Errors

The API uses standard HTTP status codes: `400` for invalid requests, `401`/`403` for authentication or authorization failures, `404` for missing resources, `429` for rate limits, `503` for unavailable dependencies, and `5xx` for server or upstream failures.

Streaming responses use SSE `data` records containing JSON objects such as `token`, `citations`, or `error`. With healing enabled, the complete answer can be produced before token records are sent. Consult the live schema and client behavior for details.
