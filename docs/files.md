# Repository file map

The [overview](README.md) describes the RAG pipeline and its HTTP, browser, and CLI entry points.

| Path | Responsibility |
| --- | --- |
| [src/api.py](../src/api.py) | FastAPI routes and job lifecycle. Coordinates job pickup, cancellation, and status updates through the shared file lock. |
| [src/ingest_queue.py](../src/ingest_queue.py) | Single-worker local executor and optional single-partition Kafka queue. Handles producer acknowledgement, consumer offsets, and shutdown. |
| [src/config.py](../src/config.py) and [.env.example](../.env.example) | Runtime settings and sample environment variables, including scalar Kafka client options. |
| [src/pipeline.py](../src/pipeline.py) and [src/ingestion](../src/ingestion) | Document loading, screening, chunking, and indexing. |
| [src/retrieval](../src/retrieval) and [src/generation](../src/generation) | Passage retrieval and answer generation with citations. |
| [src/chat](../src/chat) | User accounts and chat history, including ingest result notes. |
| [index.html](../index.html) and [scripts](../scripts) | Browser UI and command-line entry points. |
| [docker-compose.yml](../docker-compose.yml), [requirements.txt](../requirements.txt), and [setup.py](../setup.py) | Services and runtime dependencies, including Kafka and the file-lock library. |
| [tests/conftest.py](../tests/conftest.py) and [tests/test_kafka_ingest_queue.py](../tests/test_kafka_ingest_queue.py) | Isolated test queues and coverage for Kafka delivery, cancellation, rebalance, and status coordination. |
| [docs](.) | Overview, [HTTP ingestion](api.md), [deployment](deploy.md), [security](security.md), and [testing](testing.md). |

At runtime, `RAG_DATA_DIR` contains `ingest_jobs.json` and the adjacent `ingest_jobs.lock`. Status updates write a temporary file in the same directory before replacing the JSON file.
