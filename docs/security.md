# Security

Use HTTPS, a strong `RAG_API_KEY`, secure session cookies, and restrictive CORS origins for deployments. Keep provider credentials in secret files or environment variables and out of version control. Restrict access to Chroma, Redis, RabbitMQ, metrics, backups, and data volumes. Configure `RAG_MCP_ALLOWED_HOSTS` when exposing MCP.

Ingestion screening detects certain hidden text, injection signals, credentials, and configurable PII; it does not guarantee that all malicious content is detected. Review access controls, retention, secrets rotation, and backup restoration before launch. See [deployment](deploy.md).
