# Security

Use HTTPS, a strong `RAG_API_KEY`, secure session cookies, and restrictive CORS origins for deployments. Keep provider credentials in secret files or environment variables and out of version control. Restrict access to Chroma, Redis, RabbitMQ, metrics, backups, and data volumes. Configure `RAG_MCP_ALLOWED_HOSTS` when exposing MCP.

Ingestion screening detects certain hidden text, injection signals, credentials, and configurable PII; it does not guarantee that all malicious content is detected. Review access controls, retention, secrets rotation, and backup restoration before launch. See [deployment](deploy.md).


Keep the optional Celery Redis broker private. Provide `RAG_CELERY_BROKER_URL` through the environment or a `rag_celery_broker_url` secret file.

## Known dependency advisories

The CI `pip-audit` gate (`.github/workflows/supply-chain.yml`) temporarily ignores `PYSEC-2026-311`, `-3813`, `-3814`, `-3815` (`chromadb` 1.5.9, including a pre-authentication code injection) and `PYSEC-2026-4403` to `-4406` (`orjson` 3.13.0). Both are the latest releases and no patched version exists yet. Keep Chroma off untrusted networks, and remove the ignores once fixes ship.
