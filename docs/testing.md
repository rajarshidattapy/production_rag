# Testing

## Fast feedback

```bash
pytest -q
pytest -q tests/test_evaluation.py
pytest -q tests/test_deepeval_integration.py
python -m scripts.evaluate_retrieval --demo-fixture --modes vector,hybrid,hybrid_reranked
python scripts/operational_drill.py
```

The test suite covers API behavior, ingestion, retrieval, generation, self-healing, access control, citations, observability, and operations. Retrieval evaluation and the operational drill are complementary checks: the first measures relevance; the second exercises failure and recovery behavior.

Run tests with representative provider credentials only when a test explicitly needs a live provider. Unit and integration tests should stub external LLM calls and use isolated runtime data.

Install `pip install -e ".[deepeval]"` to exercise the real DeepEval metric with a stubbed judge; its optional-library tests skip when DeepEval is absent.

The retrieval evaluation loads embedding models and may download model files. `--demo-fixture` is only for the repository sample corpus; use explicit `--dataset` and `--corpus` paths for a service tenant. The operational drill starts local services and uses temporary data and fake LLM and OTLP endpoints; it prints individual check results, so inspect the report rather than relying only on its process exit status. Run `python scripts/operational_drill.py --out drill-results.json` to retain the results. These checks can take substantially longer than the unit suite.

## Container smoke check

Start one engine using the [deployment guide](deploy.md#local-compose). Run these checks after the services start. If `RAG_API_KEY` is configured, send an `Authorization: Bearer` header to `/readyz`.

```bash
curl -fsS http://localhost:8000/healthz
curl -fsS http://localhost:8000/readyz
```

Use the same Compose flags and files from startup with `ps` and `logs worker`. Verify that the API is healthy, Chroma, RabbitMQ and Redis are healthy, and the worker is consuming the ingest queue. The first image build downloads model weights.
