# Testing

## Test database

The full suite needs a dedicated PostgreSQL test database with pgvector available and a role that can create schemas and install the vector extension, or a database where the extension is already installed. CI starts one automatically. To start it locally, run the command below with Docker or substitute `podman` for `docker`.

```bash
docker run --rm -d --name rag-postgres-test -p 127.0.0.1:55432:5432 -e POSTGRES_DB=rag -e POSTGRES_USER=rag -e POSTGRES_PASSWORD=rag-test docker.io/pgvector/pgvector:0.8.2-pg17
export RAG_TEST_POSTGRES_DSN=postgresql://rag:rag-test@127.0.0.1:55432/rag
```

Wait for PostgreSQL to accept connections before running tests. In PowerShell, set the DSN with `$env:RAG_TEST_POSTGRES_DSN = 'postgresql://rag:rag-test@127.0.0.1:55432/rag'`. The suite and operational drill create and remove isolated schemas.

## Operational drill

The drill starts its own API, indexing worker, Chroma server, and fake LLM and OTLP endpoints. It needs the test database above and a RabbitMQ broker for asynchronous ingestion:

```bash
docker run --rm -d --name rag-rabbitmq-test -p 127.0.0.1:55672:5672 docker.io/library/rabbitmq:4.2.9-alpine
export RAG_TEST_RABBITMQ_URL=amqp://guest:guest@127.0.0.1:55672/%2F
python scripts/operational_drill.py
```

Wait for `docker logs rag-rabbitmq-test` to show `Server startup complete` first. In PowerShell, set the URL with `$env:RAG_TEST_RABBITMQ_URL = 'amqp://guest:guest@127.0.0.1:55672/%2F'`. The drill creates and removes its own queue, so it never consumes another queue's jobs. It exits with an error if either variable is missing or the broker is unreachable.

It prints individual check results, so inspect the report rather than relying only on its process exit status. Add `--out drill-results.json` to retain the results.

## Kafka ingestion

Run the transport tests with:

    python -m pytest -q tests/test_kafka_ingest_queue.py tests/test_ingest_queue.py

Set RAG_TEST_KAFKA_BOOTSTRAP to a broker listener reachable from the test process to include the live Kafka round trip. The broker in the [Compose profile](deploy.md#optional-kafka-ingestion) listens on the private Compose network.

## Observability profile

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests/test_observability_stack.py
docker compose -f src/deploy/docker-compose.yml config --quiet
docker compose -f src/deploy/docker-compose.yml --profile observability --profile kafka config --quiet
```

Use the [observability profile](deploy.md#optional-prometheus-and-grafana) with bearer authentication enabled for a runtime check. Confirm one healthy scrape target per replica at `http://localhost:9090/targets` and find the stream-failure panel in the provisioned Grafana dashboard.

## Fast feedback

Run `python -m pip install -e ".[celery,sql]"` before the full suite. Run `pytest -q tests/test_celery_ingestion.py` to check delivery and retries with a stub broker and isolated job store. The SQL tests use a stub PostgreSQL connection and verify authentication and redaction through the HTTP route.

```bash
pytest -q
pytest -q tests/test_evaluation.py
pytest -q tests/test_text2sql.py
pytest -q tests/test_deepeval_integration.py
python -m scripts.evaluate_retrieval --demo-fixture --modes vector,hybrid,hybrid_reranked
```

The test suite covers API behavior, ingestion, retrieval, generation, self-healing, access control, citations, observability, and operations. Retrieval evaluation and the operational drill are complementary checks: the first measures relevance; the [second](#operational-drill) exercises failure and recovery behavior.

Run tests with representative provider credentials only when a test explicitly needs a live provider. Unit and integration tests should stub external LLM calls and use isolated runtime data.

Install `pip install -e ".[deepeval]"` to exercise the real DeepEval metric with a stubbed judge; its optional-library tests skip when DeepEval is absent.

The retrieval evaluation loads embedding models and may download model files. `--demo-fixture` is only for the repository sample corpus; use explicit `--dataset` and `--corpus` paths for a service tenant. These checks can take substantially longer than the unit suite.

## Container smoke check

Start one engine using the [deployment guide](deploy.md#local-compose). Run these checks after the services start. If the API requires authentication, set `RAG_API_KEY` in your shell to the same key the API uses. Compose reads `.env` for the containers, so set the shell variable separately even if the key is in `.env`.

```bash
curl -fsS http://localhost:8000/healthz
if [ -n "${RAG_API_KEY:-}" ]; then
  curl -fsS -H "Authorization: Bearer ${RAG_API_KEY}" http://localhost:8000/readyz
else
  curl -fsS http://localhost:8000/readyz
fi
```

Use the same Compose flags and files from startup with `ps` and `logs worker`. Verify that the API, PostgreSQL, RabbitMQ, Redis, and Chroma (when started) are healthy, and the worker is consuming the ingest queue. The first image build downloads model weights.

In a fresh browser, verify that **Server default** follows the server's configured backend. To check browser switching, index a document with **Vector database** set to pgvector. Switch to ChromaDB and confirm its chunk count excludes that document. Switch back to pgvector and confirm the document is searchable. Open a saved citation after switching again to verify it still resolves against its original database.
