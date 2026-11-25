# Monitoring and observability

## Metrics

`GET /metrics` exposes Prometheus-format HTTP and self-healing metrics. Scrape every replica with Prometheus and build Grafana dashboards and alerts from the aggregated data. `/healthz` is liveness; `/readyz` is readiness; `/stats` is an operational snapshot. When `RAG_API_KEY` is configured, scrapers and readiness checks must provide its bearer token.

## OpenTelemetry

Set `MONITOR_ENABLED=true` to instrument the monitored pipeline. Configure `MONITOR_OTEL_EXPORTER_OTLP_ENDPOINT` (default `http://localhost:4318`) and `MONITOR_OTEL_SERVICE_NAME`. Metrics export to `/v1/metrics`; traces export to `/v1/traces`. Send traces to an OTLP collector connected to Grafana Tempo or another trace backend.

Pipeline traces cover query, retrieval, reranking, generation, and healing steps. They include structured input/output metadata plus model, usage, and cost attributes where available. Telemetry export is best effort and must never fail a user request.

## Practical alerts

Alert on readiness failures, elevated HTTP 5xx rate, p95 request latency, queue backlog, and sustained self-healing failures or abstentions. Do not use raw questions or documents as Prometheus labels; that would create unbounded cardinality and expose user data.

The checked-in Compose file starts the application, worker, Chroma, RabbitMQ and Redis; it does not provision Prometheus, Grafana or an OTLP collector. Deploy and secure those separately if needed. Review trace attributes and collector access before sending potentially sensitive input or output metadata to a telemetry backend.
