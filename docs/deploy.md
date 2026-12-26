# Deployment

See the [project overview](README.md) for base Compose setup.

## Optional Grafana and Prometheus

Set `GRAFANA_ADMIN_PASSWORD` to a unique password in your shell or untracked `.env`. When the API uses a bearer key, set `RAG_API_KEY` for the same Compose project. Then run:

```bash
docker compose --profile observability up --build --scale api=3
```

Open `http://localhost:3000` and sign in with `GRAFANA_ADMIN_USER` and your Grafana password. Find **RAG / RAG API - Multi-replica overview** in the provisioned dashboards. Grafana uses the password during initial setup of its data volume. For an existing installation, rotate the password in Grafana using its administration interface.

The base `docker compose up --build` command works without Grafana credentials. Both monitoring ports bind to loopback. See the [monitoring guide](monitoring_observability.md) for target discovery and panel behavior.
