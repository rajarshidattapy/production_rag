# Observability security

Keep `RAG_API_KEY` and `GRAFANA_ADMIN_PASSWORD` in your shell environment or untracked `.env`. Prometheus writes the API key to a private runtime credential file with restricted permissions. The repository's scrape configuration contains the file path.

The API continues to enforce bearer authentication on `/metrics` when `RAG_API_KEY` is set. Grafana requires an explicit password and rejects the built-in `admin` password at startup. For a Grafana volume already initialized with that password, rotate it in Grafana. Both monitoring services publish their ports to loopback.

See [deployment](deploy.md#optional-grafana-and-prometheus) for setup.
