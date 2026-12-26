# Testing ingestion

Install the development dependencies with `python -m pip install -r requirements-dev.txt`. Run the queue and API regressions with:

```bash
python -m pytest tests/test_kafka_ingest_queue.py tests/test_background_ingestion.py tests/test_api.py
```

The tests use isolated local executors and fake Kafka clients by default. They cover worker shutdown, delivery timeouts, offset recovery, cross-process status locking, cancellation, and reset validation.

To include the live-broker round trip, set `RAG_TEST_KAFKA_BOOTSTRAP` to a broker address reachable from the test process and run the same command. In the Kafka Compose network, use `kafka:9092`. For tests running on the host, use a broker with a host listener and a host-reachable advertised address.
