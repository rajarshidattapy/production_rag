# Testing

## Fast feedback

Run `python -m pip install -e ".[celery,sql]"` before the full suite. Run `pytest -q tests/test_celery_ingestion.py` to check delivery and retries with a stub broker and isolated job store. The SQL tests use a stub PostgreSQL connection and verify authentication and redaction through the HTTP route.

```bash
pytest -q
pytest -q tests/test_evaluation.py
pytest -q tests/test_text2sql.py
pytest -q tests/test_deepeval_integration.py
python -m scripts.evaluate_retrieval --demo-fixture --modes vector,hybrid,hybrid_reranked
python scripts/operational_drill.py
```

The test suite covers API behavior, ingestion, retrieval, generation, self-healing, access control, citations, observability, and operations. Retrieval evaluation and the operational drill are complementary checks: the first measures relevance; the second exercises failure and recovery behavior.

Run tests with representative provider credentials only when a test explicitly needs a live provider. Unit and integration tests should stub external LLM calls and use isolated runtime data.

Install `pip install -e ".[deepeval]"` to exercise the real DeepEval metric with a stubbed judge; its optional-library tests skip when DeepEval is absent.

The retrieval evaluation loads embedding models and may download model files. `--demo-fixture` is only for the repository sample corpus; use explicit `--dataset` and `--corpus` paths for a service tenant. The operational drill starts local services and uses temporary data and fake LLM and OTLP endpoints; it prints individual check results, so inspect the report rather than relying only on its process exit status. Run `python scripts/operational_drill.py --out drill-results.json` to retain the results. These checks can take substantially longer than the unit suite.
