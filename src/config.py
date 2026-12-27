"""Application configuration via environment variables with pydantic-settings."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StringConstraints
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from src.deploy.secret_files import SecretFilesSource

# Collection and role names: lowercase, so "HR" and "hr" can't become two different roles.
AccessName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_.-]{0,63}$")]

# Read from a secrets manager's files first (see src/deploy/secret_files.py), then the environment.
SECRET_FIELDS = (
    "openai_api_key",
    "anthropic_api_key",
    "api_key",
    "redis_url",
    "rabbitmq_url",
    "celery_broker_url",
)


class Settings(BaseSettings):
    """Central configuration for the RAG pipeline.

    All values can be overridden via environment variables or a .env file. Secrets in
    SECRET_FIELDS can also come from files, which take precedence over both.
    """

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---------- Paths ----------
    data_dir: Path = Path("data")
    chroma_path: Path = Path("data/chroma_db")
    chroma_host: str | None = None
    chroma_port: int | None = None
    golden_dataset_path: Path = Path("data/golden_dataset/dataset.jsonl")
    eval_results_path: Path = Path("data/eval_results")
    # Immutable runtime prompt versions and their active/rollback history.
    prompt_db_path: Path | None = None

    # ---------- Embedding model ----------
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dim: int = 384
    # LRU cache size for repeated/paraphrased query embeddings (0 disables caching).
    embedding_query_cache_size: int = 256

    # ---------- Optional shared state ----------
    # When unset, the app remains self-contained and uses its in-process caches/limits.
    redis_url: str | None = Field(default=None, repr=False)
    redis_key_prefix: str = "rag"
    redis_socket_timeout_seconds: float = Field(default=0.5, gt=0)
    redis_embedding_cache_ttl_seconds: int = Field(default=86_400, ge=60)

    # ---------- Background indexing ----------
    ingest_queue: Literal["rabbitmq", "kafka", "celery"] = "rabbitmq"
    kafka_bootstrap_servers: str = "127.0.0.1:9092"
    kafka_ingest_topic: str = "rag.ingest-jobs"
    kafka_consumer_group: str = "rag-ingest"
    kafka_timeout_seconds: float = Field(default=10.0, gt=0)
    kafka_client_config: dict[str, str | bool | int | float] = Field(
        default_factory=dict, repr=False
    )
    # When using RabbitMQ, this URL is required by POST /ingest/async. The API only publishes; a separate
    # ``python -m src.worker`` process consumes and indexes one job at a time.
    rabbitmq_url: str | None = Field(default=None, repr=False)
    # RabbitMQ rejects names starting with "amq." (reserved); the ingest worker would just
    # fail to declare the queue, so that's left for RabbitMQ to reject rather than checked here.
    ingest_queue_name: str = Field(default="rag.ingest", pattern=r"^[A-Za-z0-9._-]{1,128}$")

    celery_broker_url: str = Field(default="redis://127.0.0.1:6379/0", repr=False)
    celery_task_queue: str = "rag-ingest"
    celery_visibility_timeout_seconds: int = Field(default=259_200, ge=60)

    # ---------- Chunking ----------
    chunk_size: int = 800
    chunk_overlap: int = 150

    # ---------- Ingestion limits ----------
    max_file_size_mb: float = 50.0
    max_pdf_pages: int = 1000

    # ---------- Generation limits ----------
    # Caps the total characters of retrieved context sent to the LLM, as a
    # cost/runaway-prompt guardrail.
    max_context_chars: int = 12000
    # Overall limit for one query, across retries and every self-healing attempt.
    # Each LLM call also has its own client timeout. 0 disables this limit.
    query_timeout_seconds: float = 180.0

    # ---------- Retrieval ----------
    top_k_retrieval: int = 20
    top_k_rerank: int = 5
    top_k_final: int = 5
    # Upper bound for each Chroma add() call during ingestion. The effective
    # value is also capped by Chroma's own advertised maximum.
    ingest_batch_size: int = Field(default=2000, ge=1)
    # Drop chunks that repeat content already indexed from another document. Exact duplicates
    # use content_fingerprint; near duplicates use the embedding model and this cosine-like
    # similarity score. Keep the default high so overlapping chunks in one document survive.
    semantic_deduplication: bool = True
    semantic_deduplication_threshold: float = Field(default=0.985, ge=0.9, le=1.0)

    # Hybrid search (Phase 2)
    hybrid_alpha: float = 0.6  # weight for vector search (1.0 = pure vector, 0.0 = pure BM25)
    rrf_k: int = 60  # constant for Reciprocal Rank Fusion
    # HNSW index (ChromaDB). ef_search applies on startup; M / ef_construction only to new collections.
    hnsw_ef_search: int = 200
    hnsw_max_neighbors: int = 16
    hnsw_ef_construction: int = 100
    bm25_max_index_mb: int = 500  # max BM25 index file; ~1 KB/chunk, so ~2000 for 1M chunks

    # ---------- Re-ranker (Phase 2) ----------
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ---------- LLM ----------
    # Deliberately uses the conventional, un-prefixed variable so the OpenAI
    # SDK and other tooling can share the same .env file.
    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY", repr=False)
    anthropic_api_key: str | None = Field(
        default=None, validation_alias="ANTHROPIC_API_KEY", repr=False
    )
    openrouter_mode: str = "auto"
    llm_provider: Literal["openai", "anthropic"] = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024

    # ---------- Evaluation (Phase 3) ----------
    # Also used by the self-healing verifier as its faithfulness pass bar.
    faithfulness_threshold: float = 0.7
    eval_llm_model: str = "gpt-4o-mini"

    # ---------- Self-healing (Phase 4) ----------
    # Off by default so existing clients keep today's latency/cost profile;
    # enable globally here or per request (`self_heal: true` on /query).
    self_healing_enabled: bool = False
    # Total generate→verify attempts per query, including the first (3 = up to 2 repairs).
    max_healing_attempts: int = Field(default=3, ge=1, le=6)
    # LLM-judge part of the verifier. Deterministic checks always run.
    verifier_enabled: bool = True
    verifier_llm_model: str | None = None  # defaults to llm_model
    relevance_threshold: float = 0.7
    # Floor for the top vector-similarity / cross-encoder score. Not applied to
    # RRF scores, which are rank-derived rather than absolute.
    min_retrieval_score: float = 0.2
    # Fraction of the query's content terms that must appear in retrieved text.
    min_query_coverage: float = 0.4
    # Fraction of cited sentences that must lexically overlap their cited passage.
    min_citation_support: float = 0.5
    healing_llm_rewrite: bool = True
    healing_fetch_k_multiplier: float = 2.0
    healing_max_fetch_k: int = 100
    healing_context_budget_multiplier: float = 1.5
    healing_escalate_hybrid: bool = True
    # Loading the cross-encoder is expensive; only turn it on during healing
    # retries when explicitly allowed.
    healing_rerank_on_retry: bool = False

    # ---------- Document versions and authority ----------
    # How far to trust each source, 0 to 100, for resolving conflicts between documents.
    # Keys are folders inside data_dir, as JSON, e.g. {"policies": 90, "uploads": 30}.
    # The longest matching folder wins; anything else gets the default.
    source_authority: dict[str, Annotated[int, Field(ge=0, le=100)]] = {}
    default_source_authority: int = Field(default=50, ge=0, le=100)
    # Which logical collection a folder's documents belong to, and which roles may read them,
    # also as JSON by folder, e.g. {"policies/hr": "hr-policies"} and {"policies/hr": ["hr"]}.
    # Documents in no folder with roles are readable as today, subject to their owner.
    source_collections: dict[str, AccessName] = {}
    source_roles: dict[str, list[AccessName]] = {}

    # ---------- Screening text before indexing ----------
    # Credentials (API keys, private keys, tokens, passwords) are replaced before indexing.
    redact_credentials: bool = True
    # Personal data (emails, phones, card numbers, IBANs, SSNs, IP addresses): "flag" records
    # what each chunk contains and keeps the text, "redact" replaces it, "off" does neither.
    pii_mode: Literal["off", "flag", "redact"] = "flag"
    # Instruction-like text ("ignore previous instructions"): "flag" records it on the chunk,
    # "exclude" keeps the whole parent section, and its chunks, out of the index.
    injection_mode: Literal["flag", "exclude"] = "flag"
    # Sources at or above this authority are recorded but never treated as suspect, so a
    # security team's own documents about prompt injection aren't flagged or excluded.
    injection_trusted_authority: int | None = Field(default=None, ge=0, le=100)
    # Redact credentials and personal data from answers, citations, and full passages before
    # they are returned, whatever was stored. Streaming then sends the answer once it's whole.
    redact_answers: bool = False

    # ---------- Accounts and chat history ----------
    # SQLite file holding accounts and chats. Defaults to <data_dir>/chat.db.
    chat_db_path: Path | None = None
    # Turn off once accounts exist; scripts/manage_users.py can still create them.
    allow_signup: bool = True
    min_password_length: int = Field(default=8, ge=8)
    session_ttl_hours: float = Field(default=720.0, gt=0)
    # Always set on requests that arrive over HTTPS. Turn on when a proxy terminates
    # TLS and forwards plain HTTP, since the app can't see the original scheme there.
    session_cookie_secure: bool = False
    # Sign-ins and registrations from one address. Behind a proxy this needs uvicorn's
    # FORWARDED_ALLOW_IPS, or every user shares the proxy's address and this one limit.
    auth_ip_max_attempts: int = Field(default=20, ge=1)
    auth_ip_window_seconds: float = Field(default=300.0, gt=0)
    # `reset` on /ingest deletes every user's documents, so the API refuses it unless enabled.
    allow_store_reset: bool = False

    # ---------- MCP ----------
    # Serve the knowledge base to MCP clients at /mcp: search and answers, nothing that
    # changes it. Uses RAG_API_KEY like every other route, so set one on a public server.
    mcp_enabled: bool = False
    # Comma-separated host names the server is reached by, such as rag.example.com. Local
    # names are always accepted; "*" accepts any, for a proxy that rewrites Host.
    mcp_allowed_hosts: str = ""

    # ---------- Start-up ----------
    # Load and run every model, and build the search indexes, before accepting requests, so
    # no request pays for it. A model that can't load stops the server from starting.
    warm_up_on_start: bool = True
    # The reranker is only used when a request asks for it; skipping it saves memory.
    warm_up_reranker: bool = True

    # ---------- Logging ----------
    log_level: str = "INFO"
    # One JSON line per security-sensitive action (sign-ins, uploads, ingests, queries,
    # deletions, admin commands): who, what, and the outcome, never the text involved.
    audit_log_enabled: bool = True
    # Defaults to <data_dir>/audit.log. "-" writes to standard output for a log shipper.
    audit_log_path: Path | None = None

    # ---------- API / CLI ----------
    # Requires "Authorization: Bearer <key>" on every route except /healthz when set.
    api_key: str | None = Field(default=None, repr=False)
    api_url: str = "http://localhost:8000"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        secret_files = SecretFilesSource(settings_cls, SECRET_FIELDS)
        return init_settings, secret_files, env_settings, dotenv_settings, file_secret_settings

    @property
    def chat_db_file(self) -> Path:
        return self.chat_db_path or self.data_dir / "chat.db"

    @property
    def prompt_db_file(self) -> Path:
        return self.prompt_db_path or self.data_dir / "prompts.db"

    @property
    def audit_log_file(self) -> Path:
        return self.audit_log_path or self.data_dir / "audit.log"


settings = Settings()
