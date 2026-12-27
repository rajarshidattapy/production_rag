# Security

Use HTTPS, a strong `RAG_API_KEY`, secure session cookies, and restrictive CORS origins for deployments. Keep provider credentials in secret files or environment variables and out of version control. Restrict access to PostgreSQL, Chroma, Redis, RabbitMQ, metrics, backups, and data volumes. Configure `RAG_MCP_ALLOWED_HOSTS` when exposing MCP.

Use a restricted PostgreSQL role and configure TLS for remote connections. The application accepts its DSN via `RAG_POSTGRES_DSN` or a `rag_postgres_dsn` secret file. If you change `POSTGRES_PASSWORD` for a Compose deployment, update the application DSN accordingly.

For Compose, the API and worker run as UID/GID `1001:1001` and share a read-only secret mount. Set file ownership for the selected engine and keep permissions at `600`. See [local deployment](deploy.md#local-compose).

Ingestion screening detects certain hidden text, injection signals, credentials, and configurable PII; it does not guarantee that all malicious content is detected. Review access controls, retention, secrets rotation, and backup restoration before launch. See [deployment](deploy.md).

## Observability credentials

Keep the Grafana password and metrics bearer key in your environment or an untracked `.env`. Prometheus writes its key to a private runtime file. If the API uses a mounted secret file, supply the matching value to Prometheus alone through `PROMETHEUS_RAG_API_KEY`. Grafana rejects a blank password and the built-in `admin` password at startup. For an existing volume, rotate the password within Grafana. See [deployment](deploy.md#optional-prometheus-and-grafana) for setup.

## Kafka ingest

Restrict Kafka topic publishing and group access to trusted service identities. Use TLS and authentication for external brokers. Kafka carries job IDs. The worker reads sources and reset instructions from the shared SQLite record, revalidates the source path, and checks the reset setting before clearing the store. Keep SQLite and the source directory writable only by the service.

## Text-to-SQL

`/query/sql` requires `RAG_API_KEY`, `RAG_TEXT2SQL_DSN` (a PostgreSQL connection string) and `RAG_TEXT2SQL_SCHEMA` (JSON such as `{"reporting.sales":["id","amount"]}`). Configure these as process environment variables. Use a dedicated read-only role on a replica with access only to approved views and columns; restrict network access and database function privileges. The schema list guides generation and restricts table names, but column and row access must be enforced by PostgreSQL privileges and policies. All API-key holders share this database identity: do not enable it for tenants requiring different row access. Schema and questions are sent to the LLM provider; SQL results are returned to the caller. `RAG_REDACT_ANSWERS=true` applies pattern-based redaction to response text. Use approved database views and privileges to control exposure of sensitive data of every type.

The service accepts one SELECT over schema-qualified allowlisted tables, rejects subqueries, CTEs and most functions, starts a read-only transaction with a five-second statement timeout, and returns at most 100 rows. These checks are defense in depth, not a sandbox for an untrusted database or a guarantee against expensive queries, side effects of privileged functions/operators, sensitive data exposure, or incorrect SQL. Audit records contain a SQL hash and row count, not SQL or result values; callers receive the generated SQL for review. There is no confidence scoring or approval workflow.

Keep the optional Celery Redis broker private. Provide `RAG_CELERY_BROKER_URL` through the environment or a `rag_celery_broker_url` secret file.

## Known dependency advisories

The runtime image removes pip and its bootstrap bundle. This excludes the older setuptools component listed in pip's bundled SBOM for [CVE-2025-47273](https://github.com/advisories/GHSA-5rjg-fvgr-3xxf). The image vulnerability gate remains in force.

The CI `pip-audit` gate (`.github/workflows/supply-chain.yml`) temporarily ignores `PYSEC-2026-311`, `-3813`, `-3814`, `-3815` (`chromadb` 1.5.9, including a pre-authentication code injection) and `PYSEC-2026-4403` to `-4406` (`orjson` 3.13.0). Both are the latest releases and no patched version exists yet. Keep Chroma off untrusted networks, and remove the ignores once fixes ship.
