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

### Verify and stop

Open `http://localhost:8000` after `GET /healthz` succeeds. The stack runs the API, ingestion worker, RabbitMQ, Redis, and Chroma. See [container smoke checks](testing.md#container-smoke-check) for readiness and worker checks.

```bash
docker compose --env-file .env -f src/deploy/docker-compose.yml down
podman compose --env-file .env -f src/deploy/docker-compose.yml -f src/deploy/podman-compose.override.yml down
```

Run the `down` command for the engine you started. The engines have separate Chroma volumes, and both stacks bind-mount the checkout's `data/` directory. Stop one stack before starting the other from the same checkout. Back up and restore Chroma separately if you switch engines and need the same index.

Provide secrets through environment variables or optional read-only files in `secrets/`, such as `secrets/openai_api_key`. Keep `.env` and secret files out of the image. Use mode `600` for secret files and assign ownership to the host identity that maps to container UID `1001`.

## Deployment considerations

The checked-in Compose configuration is a local starting point. It publishes the API on port 8000, uses local broker credentials, and does not configure TLS. Before exposing it, change broker credentials, protect the API, put HTTPS in front of it, restrict network access, and test backups and restoration. Size the host using measurements from your workload; the API and worker can load separate models.

## Production checklist

- Terminate TLS at a reverse proxy and do not expose an unencrypted API with session cookies.
- Set `RAG_SESSION_COOKIE_SECURE=true` under HTTPS.
- Use durable volumes for data, Chroma, SQLite, and message-broker state.
- Configure `RAG_API_KEY`, host validation for MCP, and a restrictive CORS policy.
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

Choose and document: retention policy, access model, per-user cost limits, incident owner, rollback procedure, and data-deletion process. Review [feature.md](feature.md) for known gaps before setting a production launch date.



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

The runtime image (`src/deploy/Dockerfile`) applies Debian security updates and upgrades the bundled `pip` at build time, and runs as a non-root user. The publish workflow (`.github/workflows/docker-publish.yml`) blocks images with fixable HIGH or CRITICAL findings, so rebuild to pick up new OS fixes when that gate fails.
