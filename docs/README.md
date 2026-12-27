<div align="center">

# Production-Grade RAG Pipeline

**Retrieval-augmented generation as a service: vector-search baseline, optional hybrid retrieval and cross-encoder reranking, multi-provider LLMs, MCP tool exposure, and end-to-end observability.**

[![CI](https://img.shields.io/github/actions/workflow/status/rajarshidattapy/production_rag/ci.yml?branch=master&style=flat-square&logo=githubactions&logoColor=white&label=CI)](https://github.com/rajarshidattapy/production_rag/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-proprietary-555555?style=flat-square)](../LICENSE)

[Quickstart](#quickstart) · [Architecture](#architecture) · [Configuration](#configuration) · [Deployment](deploy.md) · [Observability](monitoring_observability.md)

</div>

---

| Layer | Stack |
| :-- | :-- |
| **Core** | ![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white) ![Pydantic](https://img.shields.io/badge/Pydantic-2.14%2B-E92063?style=for-the-badge&logo=pydantic&logoColor=white) |
| **Application state** | PostgreSQL for users, sessions, chats, ingestion jobs, and prompt versions |
| **Retrieval & models** | pgvector or ![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5%2B-FFDE2D?style=for-the-badge&logoColor=black) ![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white) ![Anthropic](https://img.shields.io/badge/Anthropic-191919?style=for-the-badge&logo=anthropic&logoColor=white) ![OpenRouter](https://img.shields.io/badge/OpenRouter-6566F1?style=for-the-badge&logoColor=white) |
| **Observability** | ![OpenTelemetry](https://img.shields.io/badge/OpenTelemetry-1.30%2B-F5A800?style=for-the-badge&logo=opentelemetry&logoColor=white) ![Prometheus](https://img.shields.io/badge/Prometheus-0.26%2B-E6522C?style=for-the-badge&logo=prometheus&logoColor=white) ![Grafana](https://img.shields.io/badge/Grafana-F46800?style=for-the-badge&logoColor=white) |
| **Async & messaging** | ![RabbitMQ](https://img.shields.io/badge/RabbitMQ-FF6600?style=for-the-badge&logo=rabbitmq&logoColor=white) ![Redis](https://img.shields.io/badge/Redis-DC382D?style=for-the-badge&logo=redis&logoColor=white) |
| **Deployment** | Docker Compose or rootless Podman Compose |


---

## High-level overview

```
Documents -> Loader -> Chunker -> ChromaDB or pgvector (dense vectors, per language)
                                     |
                                     +-> BM25 index (built on first hybrid query)

POST /ingest/async -> RabbitMQ (default), Kafka, or Celery -> indexing worker -> Loader (one job at a time)

Query -> Detect language -> Vector search            (default)
                            or Hybrid search         (use_hybrid=true)
                         -> Cross-encoder reranker   (only if use_reranker=true)
                         -> Context budget -> LLM -> Answer + citation list
                         -> Verify and repair        (only if self_heal=true)

POST /query/sql -> generate PostgreSQL SELECT -> validate -> read-only database -> SQL + rows

MCP clients -> /mcp (read-only) -> search_knowledge_base, ask_knowledge_base, get_passage,
                               get_section, list_documents, knowledge_base_info
```

## Architecture

**Ingestion**

```mermaid
flowchart TD
    UI[Browser UI] -->|PDF only| UPLOAD["POST /upload<br/>checks .pdf extension and size"]
    UPLOAD --> SAVE[Save under data/uploads]
    SAVE --> ASYNC["POST /ingest/async"]
    ASYNC --> QUEUE[(RabbitMQ, Kafka, or Celery)]
    QUEUE --> WORKER["Indexing worker<br/>one job at a time"]
    WORKER --> INGEST[Ingest]
    SERVER["POST /ingest<br/>or scripts/ingest.py"] -->|path inside the data directory| INGEST
    INGEST --> LOAD["Load PDF, TXT, MD, or JSON<br/>(JSON is stored as raw text)"]
    LOAD --> CHUNK[Split into overlapping chunks]
    CHUNK --> LANG[Detect language per chunk]
    LANG --> EMBED[Embed and write in batches]
    EMBED --> CHROMA[("ChromaDB or pgvector<br/>one collection per language")]
    CHROMA -.->|"built on first hybrid query,<br/>then appended on ingest"| BM25[("BM25 index<br/>one per language")]
```

**Query**

```mermaid
flowchart TD
    Q["POST /query, POST /query/stream,<br/>or scripts/query.py"] --> QLANG["Detect query language<br/>(selects one collection)"]
    QLANG --> MODE{use_hybrid?}
    MODE -->|no, default| VEC[Vector search]
    MODE -->|yes| HYB["Hybrid search: BM25 + vector,<br/>fused with alpha-weighted RRF"]
    VEC --> RR{use_reranker?}
    HYB --> RR
    RR -->|no, default| BUDGET[Apply context budget]
    RR -->|yes| RERANK["Cross-encoder rerank<br/>(wider candidate pool down to top_k)"]
    RERANK --> BUDGET
    BUDGET --> GEN[LLM generation]
    GEN --> HEAL{self_heal?}
    HEAL -->|no, default| LIST1["Build citation list<br/>(no validation)"]
    LIST1 --> RESP[Return answer and citations]
    HEAL -->|yes| VERIFY["Verify the answer,<br/>including citation validation"]
    VERIFY -->|pass| LIST2[Build citation list]
    LIST2 --> RESP
    VERIFY -->|attempts exhausted| ABSTAIN["Structured abstention<br/>(no citations)"]
    ABSTAIN --> RESP
    VERIFY -->|"fail: generation<br/>or citation"| REGEN[Repair prompt, same passages]
    REGEN --> GEN
    VERIFY -->|"fail: retrieval, query,<br/>or context"| RETRY["Rewrite query or widen retrieval<br/>(2nd+ retry: multi-query RRF)"]
    RETRY --> MODE
```

For HTTP queries, hybrid search, reranking, and self-healing are independent switches, all off by default. MCP search and question answering default to hybrid search. Instrumentation is shown separately in [Monitoring & Observability](monitoring_observability.md), because it differs by entry point.


## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows
pip install -r requirements.txt
copy .env.example .env                   # set provider key and RAG_POSTGRES_DSN
python -m uvicorn src.api:app --reload
```

Open `http://localhost:8000`, or use the API documentation at `http://localhost:8000/docs`. For a server-side document, call `POST /ingest`; then call `POST /query` with `{"question": "..."}`.

For a local PostgreSQL DSN, provision a database and a role that can create application tables. To run the API, ingestion worker, PostgreSQL, RabbitMQ, Redis, and Chroma together, follow the [Docker or Podman Compose quickstart](deploy.md#local-compose).

For opt-in Kafka ingestion and shared job status, see [Kafka deployment](deploy.md#optional-kafka-ingestion).

## Configuration

RabbitMQ is the default ingestion transport. Use the [Celery override](deploy.md#optional-celery-worker) for a Celery worker with a durable Redis broker.

Text-to-SQL is optional. Install it for development with `python -m pip install -e ".[sql]"`. See [deployment](deploy.md#text-to-sql-installation) for a system-linked production install.

Copy `.env.example` to `.env`; application settings commonly use the `RAG_` prefix; provider keys use their own names. At minimum configure an LLM provider/key. Common optional settings are `RAG_LLM_MODEL`, `RAG_DATA_DIR`, `RAG_CHROMA_PATH`, `RAG_API_KEY`, and `RAG_MCP_ENABLED`. Monitoring uses the separate `MONITOR_` prefix. Evaluation datasets are intentionally selected per corpus at the command line rather than shared across all uploaded knowledge. See the focused guides below before enabling production features.

Use the **Vector database** selector in the browser sidebar to switch between ChromaDB and pgvector. The browser follows the server default until you choose a backend. It saves your choice, so switching takes effect without an environment setting or a restart. PostgreSQL stores application state in both modes. See [vector backends and data migration](deploy.md#database-configuration-and-upgrades).

The separate Text-to-SQL endpoint is disabled until `RAG_TEXT2SQL_DSN`, `RAG_TEXT2SQL_SCHEMA`, and `RAG_API_KEY` are configured. It uses a shared PostgreSQL role, not document owner permissions; read [security](security.md) before enabling it.
Optional DeepEval answer-correctness scoring can be installed and enabled separately; see [evaluation](evaluation.md).

Use the optional [Prometheus and Grafana profile](deploy.md#optional-prometheus-and-grafana) to monitor multiple API replicas on one Docker host.

Add Python dependencies at image build time. The runtime image ships without pip. See [deployment](deploy.md#operational-safety).

## Guides

- [API reference](api.md)
- [MCP](mcp.md)
- [Monitoring and observability](monitoring_observability.md)
- [Evaluation](evaluation.md)
- [Self-healing](self_healing.md)
- [Security](security.md)
- [Deployment](deploy.md)
- [Testing](testing.md)
- [Production readiness](production_ready.md)
- [Implemented novelties](novelties.md)
- [Project file map](files.md)

## License

This project is proprietary. See [LICENSE](../LICENSE).
