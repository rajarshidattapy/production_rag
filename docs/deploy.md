# Deployment

See [the deployment overview](README.md#scaling-to-production) for the service architecture.

## Kafka ingest

For local development, set `RAG_INGEST_QUEUE=kafka` in `.env` and run `docker compose --profile kafka up`. When running the API outside Compose, configure the broker and topic using [.env.example](../.env.example).

- Use a single-partition topic and the same consumer group on each API replica.
- Mount the same writable `RAG_DATA_DIR` on every API replica. It contains both sources and the shared job-status file. The filesystem must support cross-process file locking and atomic replacement, including across hosts if the mount spans hosts.
- Set `RAG_KAFKA_CLIENT_CONFIG` to a JSON object with string, number, or boolean values. For example, `{"socket.timeout.ms":30000,"socket.keepalive.enable":true}`.
- Use the Kafka topic permissions described in the [security guide](security.md).
