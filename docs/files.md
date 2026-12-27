# Repository file map

This is a RAG (Retrieval-Augmented Generation) application: it ingests documents, indexes them in ChromaDB, retrieves relevant passages, asks an LLM to generate a cited answer, and exposes everything through an API, browser UI, CLI scripts, and MCP tools.

## Project root


| File / folder                                               | What it contains                                                                                                        |
| ----------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `src` (src)                                                 | Main Python application code.                                                                                           |
| `tests` (tests)                                             | Automated tests for every major feature.                                                                                |
| `data` (data)                                               | Runtime data: uploaded documents, vector index, SQLite databases, evaluation datasets.                                  |
| `scripts` (scripts)                                         | Command-line utilities for ingesting, querying, evaluating, benchmarking, and administration.                           |
| `docs` (docs)                                               | Focused project documentation: overview, API, MCP, monitoring, evaluation, self-healing, security, deployment, testing, production readiness, novelties, and file map. |
| `index.html` (index.html)                                   | Single-page browser chat/upload UI served by the API.                                                                   |
| `docs.html` (docs.html)                                     | Browser-based renderer for the Markdown files in `docs/`.                                                               |
| `pyproject.toml` (pyproject.toml)                           | Python project metadata, tooling configuration, lint/test settings.                                                     |
| `requirements-celery.txt` | Optional Celery and Redis transport dependencies for the container build and audit. |
| `requirements.txt` (requirements.txt)                       | Python dependencies.                                                                                                    |
| `setup.py` (setup.py) | Package/install definition and optional Text-to-SQL extras for binary and system-linked PostgreSQL drivers.                                                                    |
| `src/deploy/Dockerfile`                                     | Container image build instructions for the API/worker.                                                                  |
| `src/deploy/compose.celery.yml` | Opt-in Celery transport and durable Redis broker. |
| `src/deploy/docker-compose.yml`                             | Local deployment for the API, worker, RabbitMQ, Redis, and Chroma, with optional Kafka and observability profiles.                                      |
| [deploy/observability](../deploy/observability) | Prometheus scrape settings, Grafana provisioning, and the multi-replica dashboard. |
| [tests/test_observability_stack.py](../tests/test_observability_stack.py) | Checks Compose profiles, mount paths, scrape settings, and dashboard queries. |
| `.env`                        | Local runtime settings and secrets; do not commit/share it.                                                             |
| `.env.example`        | Example environment configuration; see source settings for the full set.                                                              |
| `.github`                  | GitHub automation: CI, Docker publishing, dependency updates, supply-chain checks.                                      |
| `graphify-out` (graphify-out)                               | Generated codebase graph/report artifacts; not application source.                                                      |
| `.venv`                      | Local Python virtual environment.                                                                                       |
| `.pytest_cache`, `.mypy_cache`, `.ruff_cache`               | Generated caches from tests, type checking, and linting.                                                                |
| `.git`                                                      | Git history and repository metadata.                                                                                    |


## `src/` — application code


| Area               | Files                                                                                              | Responsibility                                                                                                                  |
| ------------------ | -------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| API layer          | `api.py` (src/api.py)                                            | FastAPI app and HTTP endpoints: health, upload, ingest, query, streaming, users, chats, job status, metrics.                    |
| Core orchestration | `pipeline.py` (src/pipeline.py)                        | The central RAG flow: load → screen → chunk → index → retrieve → generate → cite; also controls access and document visibility. |
| Text-to-SQL | `text2sql.py` | Generates and validates restricted PostgreSQL SELECTs and retrieves bounded results with a read-only transaction. Loaded only by the optional SQL route. |
| Settings           | `config.py` (src/config.py)                                | Reads and validates `RAG_*` environment configuration.                                                                          |
| Celery transport | `celery_app.py` (src/celery_app.py) | Publishes job IDs and consumes them using the shared ingestion job store. |
| Background worker  | `worker.py` (src/worker.py)                                | RabbitMQ or Kafka consumer that processes queued ingestion jobs.                                                                         |
| MCP                | `mcp_server.py` (src/mcp\_server.py)                       | Read-only MCP interface for external AI clients: search, ask, inspect passages/sections/documents.                              |
| Auditing           | `audit.py` (src/audit.py)                                    | Audit logging for security-sensitive operations.                                                                                |
| Secrets            | `secret_files.py` (src/deploy/secret\_files.py)                     | Supports reading secrets from mounted files, useful in containers/Kubernetes.                                                   |
| Shared state       | `shared_state.py` (src/shared\_state.py)                     | Redis-backed embedding cache and distributed rate/attempt limits.                                                               |
| Prompts            | `prompt_catalog.py` (src/prompt\_catalog.py)             | Defines built-in prompt templates.                                                                                              |
| Prompt versions    | `prompt_management.py` (src/prompt\_management.py) | Stores, versions, activates, validates, and rolls back prompts.                                                                 |


### `src/ingestion/` — document preparation


| File                                                                                      | Purpose                                                                                    |
| ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| `loader.py` (src/ingestion/loader.py)             | Loads PDF, TXT, Markdown, and JSON files; extracts file/PDF metadata.                      |
| `screening.py` (src/ingestion/screening.py) | Detects/removes unsafe hidden text, prompt-injection signals, secrets, and PII.            |
| `chunker.py` (src/ingestion/chunker.py)         | Splits documents into parent sections and retrieval chunks.                                |
| `metadata.py` (src/ingestion/metadata.py)     | Builds and validates metadata such as versions, hashes, source details, and access fields. |
| `jobs.py` (src/ingestion/jobs.py)                     | SQLite-backed ingestion-job state, progress, cancellation, retries.                        |
| `queue.py` (src/ingestion/queue.py)                 | RabbitMQ publishing and consumption for background ingestion. |
| [kafka.py](../src/ingestion/kafka.py) | Optional single-partition Kafka transport and manual offset commits for ingest job IDs. |


### `src/retrieval/` — finding relevant knowledge


| File                                                                                     | Purpose                                                                                          |
| ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `vector_store.py` (src/retrieval/vector\_store.py) | ChromaDB storage, embeddings, language collections, filtering, deduplication, and vector search. |
| `hybrid.py` (src/retrieval/hybrid.py)            | BM25 keyword retrieval plus vector search fused through reciprocal-rank fusion.                  |
| `reranker.py` (src/retrieval/reranker.py)    | Cross-encoder reranking to reorder retrieved passages by relevance.                              |


### `src/generation/` — answer generation


| File                                                                                       | Purpose                                                                       |
| ------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------- |
| `generator.py` (src/generation/generator.py) | Builds grounded prompts and generates RAG answers.                            |
| `llm_client.py` (src/generation/llm\_client.py)    | Provider abstraction for OpenAI, Anthropic, and OpenRouter-compatible models. |
| `citations.py` (src/generation/citations.py) | Produces citation objects and concise source snippets.                        |


### `src/healing/` — self-correcting RAG

Optional self-healing logic that verifies the generated answer and retries intelligently.


| File                                                                                                         | Purpose                                                                          |
| ------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------- |
| `state_machine.py` (src/healing/state\_machine.py)                 | Controls verify → repair/retrieve again → abstain decision flow.                 |
| `verifier.py` (src/healing/verifier.py)                          | Checks citation validity, retrieval quality, refusals, and answer grounding.     |
| `failure_classifier.py` (src/healing/failure\_classifier.py) | Identifies whether a failure is caused by retrieval, generation, citations, etc. |
| `query_rewriter.py` (src/healing/query\_rewriter.py)             | Rewrites weak queries for a better second retrieval attempt.                     |
| `adaptive_retrieval.py` (src/healing/adaptive\_retrieval.py)   | Widens or changes retrieval strategy after failures.                             |
| `query_analysis.py` (src/healing/query\_analysis.py)             | Extracts query terms and measures context coverage.                              |
| `integration.py` (src/healing/integration.py)              | Connects the healing engine to the normal RAG pipeline.                          |
| `metrics.py` (src/healing/metrics.py)                              | Collects repair/self-healing metrics.                                            |
| `types.py` (src/healing/types.py)                                      | Shared Pydantic models/enums for healing state.                                  |
| `prompts.py` (src/healing/prompts.py)                              | Prompt templates used during verification and repair.                            |


### Other `src/` packages


| Folder                        | Purpose                                                                                          |
| ----------------------------- | ------------------------------------------------------------------------------------------------ |
| `chat` (src/chat)             | SQLite chat history, users, authentication, sessions, and rate limits.                           |
| `evaluation` (src/evaluation) | Corpus- and owner-scoped golden-dataset evaluation for answer quality, retrieval quality, relevance, and faithfulness; `deepeval_scorer.py` adds optional reference-based correctness. |
| `monitoring` (src/monitoring) | Prometheus metrics, OpenTelemetry tracing, Langfuse hooks, pricing/usage tracking wrappers.      |
| `translator` (src/translator) | English, German, and Spanish translation catalogs (`.po` source / `.mo` compiled).               |
| `utils` (src/utils)           | Shared retry logic, language translation helpers, page-number query parsing, and usage counters. |


## `scripts/` — commands for operating the system


| Script                                                                                                 | What it does                                                                |
| ------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------- |
| `ingest.py` (scripts/ingest.py)                                | Index a document or directory from the command line.                        |
| `query.py` (scripts/query.py)                                    | Ask the knowledge base from the command line.                               |
| `evaluate.py` (scripts/evaluate.py)                        | Run answer-quality evaluation against an explicitly selected corpus dataset, optionally scoped to an owner.                     |
| `evaluate_retrieval.py` (scripts/evaluate\_retrieval.py) | Measure Recall, Precision, MRR, and NDCG for an explicitly selected corpus/dataset pair. |
| `load_test.py` (scripts/load\_test.py)                             | Concurrent-load and soak testing for `/query`.                              |
| `operational_drill.py` (scripts/operational\_drill.py)           | Exercises operational failure/recovery scenarios.                           |
| `bench_vector_store.py` (scripts/bench\_vector\_store.py)        | Benchmarks vector-store performance.                                        |
| `cache_models.py` (scripts/cache\_models.py)                   | Pre-downloads/caches ML models for deployment.                              |
| `compile_locales.py` (scripts/compile\_locales.py)           | Compiles translation `.po` files into `.mo` files.                          |
| `manage_prompts.py` (scripts/manage\_prompts.py)             | Create/list/activate/roll back prompts.                                     |
| `manage_users.py` (scripts/manage\_users.py)                     | User/account administration.                                                |
| `bump_version.py` (scripts/bump\_version.py)                 | Updates the project version consistently.                                   |


## `data/` — runtime and sample data


| Folder/file                             | Contents                                                                  |
| --------------------------------------- | ------------------------------------------------------------------------- |
| `sample_docs` (data/sample\_docs)       | Small example documents used for demos and retrieval evaluation.          |
| `golden_dataset` (data/golden\_dataset) | Bundled sample-corpus fixtures; store customer datasets and baselines with their evaluated corpus.  |
| `uploads/`                              | PDFs uploaded from the browser UI.                                        |
| `chroma_db/`, `chroma_server/`          | Persisted ChromaDB vector-store files.                                    |
| `bm25_index_rag_docs_en.json`           | Persisted English BM25 keyword index.                                     |
| `chat.db`                               | SQLite database for users, sessions, chats, messages, and ingestion jobs. |
| `prompts.db`                            | SQLite database holding managed prompt versions.                          |
| `eval_results/`                         | Generated evaluation results.                                             |
| `monitoring/`                           | Locally persisted monitoring/tracing-related runtime data.                |


## `tests/`

Each `test_*.py` mirrors a feature area: API, ingestion, retrieval, hybrid search, self-healing, document versions, access control, MCP, chat history, prompt rollback, monitoring, Redis state, and operational/load behavior. `conftest.py` (tests/conftest.py) provides common fixtures and test setup.

Runtime files and local caches may be absent from a fresh checkout.
