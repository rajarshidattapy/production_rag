# Monitoring and observability

The optional Compose profile provisions Prometheus and Grafana for API replicas on one Docker host. Prometheus uses the Compose `api` DNS name to scrape each replica individually. Separate hosts need their own target discovery. See [deployment](deploy.md#optional-grafana-and-prometheus) for setup.

Prometheus sends `RAG_API_KEY` as the bearer credential when it is configured. Check `http://localhost:9090/targets` for a separate healthy target per replica.

The **RAG API - Multi-replica overview** dashboard shows per-replica and aggregate traffic, HTTP 5xx percentage, P95 route latency, self-healing outcomes, and memory. The **Stream failures after HTTP 200** panel shows failures per second by route and reason from `rag_http_stream_errors_total`. The series first appears when the API records a stream failure.

See the [project overview](README.md#monitoring--observability) for the application dashboard and OpenTelemetry integration.
