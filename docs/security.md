# Ingest security

The API confines ingest sources to `RAG_DATA_DIR`. Queue workers validate the source again when the job starts. A reset requires `RAG_ALLOW_STORE_RESET=true` on both the API handling the submission and the worker that executes it. Workers require a JSON boolean for `reset` and fail malformed messages.

Give Kafka topic write access to the API producers and restrict topic and consumer-group access to trusted service identities. Protect the shared ingest directory with filesystem permissions so only the service can change sources and job records. See the [deployment guide](deploy.md#kafka-ingest) for the shared filesystem requirements.
