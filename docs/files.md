# Repository file map

See the [project overview](README.md) for the application architecture and entry points.

| Path | Responsibility |
| --- | --- |
| [src](../src) and [index.html](../index.html) | RAG pipeline, HTTP service, and browser UI. |
| [src/api.py](../src/api.py) | HTTP routes, authentication, and Prometheus request and stream metrics. |
| [src/monitoring](../src/monitoring) | Optional OpenTelemetry and Langfuse instrumentation. |
| [docker-compose.yml](../docker-compose.yml) and [.env.example](../.env.example) | Base stack, opt-in Prometheus and Grafana services, and deployment settings. |
| [deploy/observability/prometheus.yml](../deploy/observability/prometheus.yml) | Per-replica service discovery and bearer-authenticated metrics scrapes. |
| [deploy/observability/grafana/provisioning](../deploy/observability/grafana/provisioning) | Provisions the Prometheus data source and dashboard provider. |
| [deploy/observability/grafana/dashboards/rag-overview.json](../deploy/observability/grafana/dashboards/rag-overview.json) | Multi-replica dashboard, including stream failures grouped by route and reason. |
| [tests/test_observability_stack.py](../tests/test_observability_stack.py) and [requirements-dev.txt](../requirements-dev.txt) | Configuration checks and their YAML parser dependency. |
| [scripts](../scripts), [data](../data), and [tests](../tests) | CLI tools, sample and evaluation data, and automated tests. |
| [docs](.) | Project overview, [deployment](deploy.md), [monitoring](monitoring_observability.md), [security](security.md), and [testing](testing.md). |
