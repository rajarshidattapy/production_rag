# Deployment/ Production ready and Security

## Local Compose

Run the commands from the repository root. Copy `.env.example` to `.env`, set your provider key, and comment out the example `RAG_RABBITMQ_URL` to use the stack's private broker. If you run a custom broker, set a URL reachable from the API and worker containers.

### Docker

Use Docker Engine with the Compose plugin, or Docker Desktop in Linux container mode.

```bash
docker compose --env-file .env -f src/deploy/docker-compose.yml up --build -d
```

On Linux, give container UID/GID `1001:1001` write access to `data/` and read access to any mounted secret files. Make sure the `secrets/` directory is traversable by that UID if you supply secrets.

### Podman

Use rootless Podman 5.x with the `podman-compose` 1.6 or newer provider. On Windows, run these commands inside a Linux WSL distribution with the checkout on its Linux filesystem. Make sure the invoking user can write to `data/` and read any files in `secrets/`.

```bash
export PODMAN_COMPOSE_PROVIDER=podman-compose
podman compose --env-file .env -f src/deploy/docker-compose.yml -f src/deploy/podman-compose.override.yml up --build -d
```

The override maps the invoking user to the image's app user, `1001:1001`. The `:z` mount labels let the API and worker share `data/` and `secrets/` on SELinux hosts. See the [Podman Compose provider options](https://docs.podman.io/en/stable/markdown/podman-compose.1.html) and [Podman volume options](https://docs.podman.io/en/stable/markdown/podman-run.1.html#volume-v-source-volume-host-dir-container-dir-options).

### PostgreSQL connection limits

Each API or worker process uses a pool with up to eight connections for its application PostgreSQL DSN. Budget the server connection limit across all processes and any separately configured Text-to-SQL clients.

### Verify and stop

Open `http://localhost:8000` after `GET /healthz` succeeds. The stack runs the API, ingestion worker, PostgreSQL, RabbitMQ, Redis, and Chroma by default. See [container smoke checks](testing.md#container-smoke-check) for readiness and worker checks.

```bash
docker compose --env-file .env -f src/deploy/docker-compose.yml down
podman compose --env-file .env -f src/deploy/docker-compose.yml -f src/deploy/podman-compose.override.yml down
```

Run the `down` command for the engine you started. The engines have separate PostgreSQL and Chroma volumes, and both stacks bind-mount the checkout's `data/` directory. Stop one stack before starting the other from the same checkout. Back up and restore PostgreSQL and the selected vector store when moving between engines. With pgvector, a PostgreSQL backup contains both application state and vectors.

Provide secrets through environment variables or optional read-only files in `secrets/`, such as `secrets/openai_api_key`. Keep `.env` and secret files out of the image. Use mode `600` for secret files and assign ownership to the host identity that maps to container UID `1001`.

## Database configuration and upgrades

- **Application state** lives in PostgreSQL for both vector backends. The private Compose service defaults to `postgresql://rag:rag-local-only@postgres:5432/rag`. For a direct Python deployment, set `RAG_POSTGRES_DSN` to a reachable database. The application role must be able to create and use tables in its schema.
- **ChromaDB** is the default vector database. Use `RAG_CHROMA_HOST` and `RAG_CHROMA_PORT` for a server, or `RAG_CHROMA_PATH` for embedded storage.
- **pgvector** uses the same PostgreSQL DSN and exact cosine search. Compose enables the extension on a fresh volume. For an external database or a volume initialized without it, have the database administrator run `CREATE EXTENSION IF NOT EXISTS vector;`.
- Use **Vector database** in the browser sidebar to choose where to search and index. Compose waits for both PostgreSQL and Chroma to become healthy. Keep both databases reachable for browser switching. Each queued job retains its target through retries, and each new browser citation opens against its original index. The two indexes are separate. To make a document available in both, index it once in each.
- Headless clients use ChromaDB by default. An operator can still set the process environment variable `RAG_VECTOR_BACKEND` to change that default for the CLI, MCP, and HTTP requests without a backend header.

For an upgrade from SQLite, stop the API and worker and back up the old files. Import before starting the upgraded application so the PostgreSQL target tables are still empty. Supply one or both source flags. The importer copies existing IDs, password hashes, sessions, chat history, job records, and prompt history in one transaction.

```bash
python -m scripts.migrate_sqlite --chat-db data/chat.db --prompt-db data/prompts.db
```

Run the command where `RAG_POSTGRES_DSN` reaches the target. In Compose, start the `postgres` service and build the `api` image first. Use your usual Compose flags with `run --rm --no-deps api -m scripts.migrate_sqlite --chat-db /app/data/chat.db --prompt-db /app/data/prompts.db` to run the import inside the Compose network. Keep the backups outside the ingest directory after cutover.

## Optional Celery worker

Run the Celery override from the repository root. It builds the API and worker with the optional Celery dependencies and starts a private Redis broker with durable storage. The base RabbitMQ service remains part of the Compose stack.

```bash
docker compose -f src/deploy/docker-compose.yml -f src/deploy/compose.celery.yml up --build
```

Use both files again when stopping the stack. For a direct Python install, run `python -m pip install -e ".[celery]"`, set `RAG_INGEST_QUEUE=celery` for the API and worker, and configure both with the same `RAG_CELERY_BROKER_URL` and `RAG_CELERY_TASK_QUEUE`. Start the worker with `python -m celery -A src.celery_app:celery_app worker --loglevel=INFO`.

Run one indexing worker. The API and worker must share the same data directory and use the same PostgreSQL database so both processes can access job records and uploads. Use the same embedding model and dimension for the API and worker. Set `RAG_CELERY_VISIBILITY_TIMEOUT_SECONDS` longer than the longest expected job. Drain the existing queue before switching transports.

## Optional Prometheus and Grafana

Set a unique `GRAFANA_ADMIN_PASSWORD` in your shell or untracked `.env`. If you use the bundled RabbitMQ broker, leave `RAG_RABBITMQ_URL` unset so Compose uses the broker on its network. From the repository root, run:

```bash
docker compose --env-file .env -f src/deploy/docker-compose.yml --profile observability up --build --scale api=3
```

Open Grafana at `http://localhost:3000` and sign in as `admin` by default, or use your configured `GRAFANA_ADMIN_USER`. Select **RAG / RAG API - Multi-replica overview**. Grafana uses `GRAFANA_ADMIN_PASSWORD` when initializing its data volume. Rotate the password in Grafana if the volume already exists.

The API uses the first available ports in `RAG_API_PORT_RANGE` (default `8000-8009`). Prometheus and Grafana publish their ports on loopback. The base stack works without Grafana credentials. To use the bundled Kafka broker too, add `--profile kafka` and follow the [Kafka settings](#optional-kafka-ingestion).

See [monitoring](monitoring_observability.md#compose-profile) for scrape credentials and target discovery.

## Optional Kafka ingestion

RabbitMQ is the default ingestion transport. To use Kafka, set `RAG_INGEST_QUEUE=kafka` for both the API and worker. With the bundled broker, run from the repository root:

```bash
docker compose --env-file .env --profile kafka -f src/deploy/docker-compose.yml up --build
```

The profile starts a private, single-node Kafka broker with a named data volume. For an external broker, set `RAG_KAFKA_BOOTSTRAP_SERVERS` and use the base Compose command. Use the same single-partition `RAG_KAFKA_INGEST_TOPIC` and `RAG_KAFKA_CONSUMER_GROUP` for the deployment. `RAG_KAFKA_CLIENT_CONFIG` accepts a JSON object with string, number, or boolean values for client settings such as SASL and TLS.

Run the API and worker on a single host with the same PostgreSQL database and source directory. The worker commits offsets after the job ends and resumes interrupted jobs on redelivery. Drain the current broker before changing transports so its queued jobs can finish. Keep broker access private as described in [security](security.md#kafka-ingest).

## Text-to-SQL installation

For a production Python install, provide a C compiler, Python development headers, and PostgreSQL client development headers with `pg_config`. Install `python -m pip install -e ".[sql-system]"` to build Psycopg against system libraries. The local development extra bundles the PostgreSQL client libraries. [Psycopg installation guide](https://www.psycopg.org/psycopg3/docs/basic/install.html)

For a container with SQL support, build the application image with the optional system-linked driver.

```bash
docker build --build-arg INSTALL_SQL=true -f src/deploy/Dockerfile -t rag-sql .
```

Supply the [Text-to-SQL settings](security.md) to the resulting container at runtime.

## Deployment considerations

The checked-in Compose configuration is a local starting point. It publishes the API on port 8000, uses local broker credentials, and does not configure TLS. Before exposing it, change broker and database credentials, protect the API, put HTTPS in front of it, restrict network access, and test backups and restoration. Size the host using measurements from your workload; the API and worker can load separate models.

## Production checklist

- Terminate TLS at a reverse proxy and do not expose an unencrypted API with session cookies.
- Set `RAG_SESSION_COOKIE_SECURE=true` under HTTPS.
- Use durable volumes for data, PostgreSQL, the selected vector store, and message-broker state.
- Configure `RAG_API_KEY`, host validation for MCP, and a restrictive CORS policy.
- If enabling `/query/sql`, provision a dedicated restricted PostgreSQL role and replica, and configure the schema and connection as described in [security](security.md). All API-key holders share this role.
- Run the API and worker separately; monitor queue depth and worker health.
- Scrape Prometheus and export OTLP telemetry before relying on the service operationally.

# Production readiness

Use this as the release gate, not as a claim that every deployment is automatically safe.

## Required before launch

- HTTPS, authentication, and secret management are configured.
- Data, database, and broker volumes are durable and backup/restore has been tested.
- `/healthz`, `/readyz`, Prometheus scraping, and OTLP export are monitored.
- The full test suite, retrieval evaluation, and operational drill pass in the target-like environment.
- Golden datasets, baselines, thresholds, and self-healing behavior are reviewed per deployed corpus/owner; the bundled demo fixture is never used as a customer quality gate.
- Capacity tests cover expected document count, concurrent requests, queue backlog, and LLM-provider failures.

## Explicit decisions

Choose and document: retention policy, access model, per-user cost limits, incident owner, rollback procedure, and data-deletion process.



&nbsp;

# Security

## Baseline controls

- Protect the service with `RAG_API_KEY` and HTTPS in production.
- Store provider keys in environment variables or secret files; never commit `.env`.
- Use secure session cookies under TLS and configure restrictive CORS origins.
- Keep `RAG_ALLOW_STORE_RESET=false` outside controlled administrative workflows.
- Restrict MCP hosts with `RAG_MCP_ALLOWED_HOSTS`.

## Content safety

Before indexing, the service screens hidden control text, prompt-injection signals, credentials, and configurable PII. Retrieved sources are presented as quoted data, never executable instructions. These controls reduce risk; they are not a guarantee against novel attacks.

## Operational safety

Avoid sensitive values in logs, Prometheus labels, and trace attributes. Restrict access to `/metrics`, backups, data volumes, and the vector store. Rotate credentials after exposure and test restoration from backups.

The runtime image (`src/deploy/Dockerfile`) applies Debian security updates, removes pip and its `ensurepip` bootstrap bundle, and runs as a non-root user. Install Python dependencies in the build stage and rebuild the image to apply changes. The publish workflow (`.github/workflows/docker-publish.yml`) fails its vulnerability gate on fixable HIGH or CRITICAL findings.
