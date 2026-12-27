# Monitoring and observability

## Metrics

`GET /metrics` exposes Prometheus-format HTTP and self-healing metrics. Scrape every replica with Prometheus and build Grafana dashboards and alerts from the aggregated data. `/healthz` is liveness; `/readyz` is readiness; `/stats` is an operational snapshot. When `RAG_API_KEY` is configured, scrapers and readiness checks must provide its bearer token.

## Compose profile

The [optional observability profile](deploy.md#optional-prometheus-and-grafana) provisions Prometheus and Grafana for API replicas on one Docker host. Prometheus discovers the replicas individually through Compose DNS. Separate hosts need cross-host discovery.

If the API uses a bearer key from the Compose environment, Prometheus uses the same `RAG_API_KEY`. If the API reads a key from a mounted secret file, supply the matching value to Prometheus through `PROMETHEUS_RAG_API_KEY`. Check `http://localhost:9090/targets` for a healthy scrape target per API replica.

The dashboard includes aggregate and per-replica request rates, HTTP 5xx percentage, P95 route latency, self-healing outcomes, and memory. **Stream failures after HTTP 200** groups `rag_http_stream_errors_total` by route and reason. A stream failure must occur before its series appears.

## OpenTelemetry

Set `MONITOR_ENABLED=true` to instrument the monitored pipeline. Configure `MONITOR_OTEL_EXPORTER_OTLP_ENDPOINT` (default `http://localhost:4318`) and `MONITOR_OTEL_SERVICE_NAME`. Metrics export to `/v1/metrics`; traces export to `/v1/traces`. Send traces to an OTLP collector connected to Grafana Tempo or another trace backend.

Pipeline traces cover query, retrieval, reranking, generation, and healing steps. They include structured input/output metadata plus model, usage, and cost attributes where available. Telemetry export is best effort and must never fail a user request.

## Practical alerts

Alert on readiness failures, elevated HTTP 5xx rate, p95 request latency, queue backlog, and sustained self-healing failures or abstentions. Do not use raw questions or documents as Prometheus labels; that would create unbounded cardinality and expose user data.

The base stack includes PostgreSQL, RabbitMQ, Redis, and Chroma.

Run an OTLP collector separately when exporting telemetry from the Compose deployment. Review trace attributes and collector access before sending potentially sensitive input or output metadata to a telemetry backend.
