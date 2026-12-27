"""Shared embedding and retrieval operations for ChromaDB and pgvector."""

from __future__ import annotations

import logging
import threading
import time
import uuid
import zlib
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar

import chromadb
import httpx
import numpy as np
from chromadb.api.shared_system_client import SharedSystemClient
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import InternalError, NotFoundError

from src.database import PostgresUnavailableError, check_postgres
from src.ingestion.chunker import Chunk
from src.retrieval.pgvector_store import PgVectorCollection
from src.shared_state import RedisEmbeddingCache, get_redis_client
from src.utils.retry import retry_with_backoff

logger = logging.getLogger(__name__)

# Module-level cache so all VectorStore instances using the same model share one copy.
_EMBEDDING_MODEL_CACHE: dict[str, Any] = {}
# Concurrent first requests would otherwise each load the model, using its memory twice.
_EMBEDDING_MODEL_LOCK = threading.Lock()

T = TypeVar("T")

# Records stored only to be fetched by ID still need a vector in Chroma.
_PLACEHOLDER_DIM = 8

# Embedded Chroma 1.5.9 sometimes can't read a freshly written collection: every query fails
# with this error, retries don't clear it, yet the data on disk is fine and a newly opened
# client reads it. See https://github.com/chroma-core/chroma/issues/7946.
_HNSW_READER_ERROR = "hnsw segment reader"
# Each reopen leaves the old client's memory behind until it can be collected, so a store
# that is really broken must not reopen on every query.
_REOPEN_MIN_INTERVAL_SECONDS = 30.0
# Chroma shares one client system per path. Stores on the same path move to a new one together.
_client_lock = threading.Lock()
_client_generations: dict[str, int] = {}
_last_reopen: dict[str, float] = {}


def _chroma_value(value: Any) -> Any:
    """Keep types that metadata filters compare: numbers (page >= 3) and string lists (roles)."""
    if isinstance(value, int | float):
        return value
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        return value
    return str(value)


class VectorStoreUnavailableError(RuntimeError):
    """The vector database cannot be reached: a server-side outage, not bad input."""


@contextmanager
def _postgres_errors() -> Iterator[None]:
    """Report a PostgreSQL outage the way a Chroma outage is reported."""
    try:
        yield
    except PostgresUnavailableError as exc:
        raise VectorStoreUnavailableError(str(exc)) from exc


class VectorStore:
    """A vector store for dense retrieval.

    Manages embedding computation and similarity search over document chunks.
    """

    def __init__(
        self,
        collection_name: str = "rag_docs",
        persist_path: Path | str | None = None,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedding_dim: int = 384,
        chroma_host: str | None = None,
        chroma_port: int | None = None,
        embedding_query_cache_size: int = 256,
        redis_url: str | None = None,
        redis_key_prefix: str = "rag",
        redis_socket_timeout_seconds: float = 0.5,
        redis_embedding_cache_ttl_seconds: int = 86_400,
        ingest_batch_size: int = 2000,
        hnsw_ef_search: int = 200,
        hnsw_max_neighbors: int = 16,
        hnsw_ef_construction: int = 100,
        backend: str = "chroma",
        postgres_dsn: str | None = None,
    ) -> None:
        if ingest_batch_size <= 0:
            raise ValueError(f"ingest_batch_size must be positive, got {ingest_batch_size}")
        self.collection_name = collection_name
        self.persist_path = Path(persist_path) if persist_path else Path("data/chroma_db")
        self.embedding_model_name = embedding_model
        self.embedding_dim = embedding_dim
        self.chroma_host = chroma_host
        self.chroma_port = chroma_port
        self.ingest_batch_size = ingest_batch_size
        self.hnsw_ef_search = hnsw_ef_search
        self.hnsw_max_neighbors = hnsw_max_neighbors
        self.hnsw_ef_construction = hnsw_ef_construction
        self.backend = backend
        self.postgres_dsn = postgres_dsn
        self._collection: Any

        # Lazy-load embedding function
        shared_cache = None
        if redis_url and embedding_query_cache_size > 0:
            shared_cache = RedisEmbeddingCache(
                get_redis_client(redis_url, redis_socket_timeout_seconds),
                redis_key_prefix,
                embedding_model,
                redis_embedding_cache_ttl_seconds,
            )
        self._embedding_fn = _ChromaEmbeddingFunction(
            model_name=embedding_model,
            query_cache_size=embedding_query_cache_size,
            shared_cache=shared_cache,
        )

        if self.backend == "pgvector":
            with _postgres_errors():
                self._collection = PgVectorCollection(
                    postgres_dsn, collection_name, self._embedding_fn
                )
            return
        if self.backend != "chroma":
            raise ValueError(f"Unsupported vector backend: {self.backend}")

        # Initialise ChromaDB client
        if self.chroma_host:
            _host: str = self.chroma_host  # narrow str | None → str for the closure

            def _init_client():
                try:
                    client = chromadb.HttpClient(
                        host=_host,
                        port=self.chroma_port or 8000,
                        settings=ChromaSettings(anonymized_telemetry=False),
                    )
                    client.heartbeat()
                except (ValueError, httpx.TransportError) as exc:
                    # Chroma reports an unreachable server as ValueError, which callers
                    # would otherwise treat as invalid user input.
                    raise VectorStoreUnavailableError(
                        f"Cannot reach Chroma at {_host}:{self.chroma_port or 8000}"
                    ) from exc
                return client

            self._client = retry_with_backoff(_init_client, retries=3, backoff_in_seconds=0.5)
        else:
            self.persist_path.mkdir(parents=True, exist_ok=True)
            self._client = self._open_embedded_client()

        self._client_generation = _client_generations.get(str(self.persist_path), 0)
        self._collection = retry_with_backoff(
            self._get_or_create_collection, retries=5, backoff_in_seconds=1.0
        )
        self._apply_search_ef()
        logger.info(
            "VectorStore initialised: collection=%s, path=%s",
            collection_name,
            self.persist_path,
        )

    def _open_embedded_client(self) -> Any:
        return chromadb.PersistentClient(
            path=str(self.persist_path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )

    def _follow_reopened_client(self) -> None:
        """Move to the current client if another store on this path has reopened it."""
        if self.chroma_host:
            return
        key = str(self.persist_path)
        if self._client_generation == _client_generations.get(key, 0):
            return
        with _client_lock:
            self._connect_to_current_client(key)

    def _connect_to_current_client(self, key: str) -> None:
        self._client = self._open_embedded_client()
        self._collection = self._get_or_create_collection()
        self._client_generation = _client_generations.get(key, 0)

    def _reopen_client(self) -> bool:
        """Replace this path's client system, working around the read failure above.

        Only the shared entry is replaced. The old system isn't stopped, because other
        threads may still be using it. Returns False if there's nothing to reopen, or if
        one was just opened, in which case the error isn't the one reopening can fix.
        """
        if self.chroma_host:
            return False
        key = str(self.persist_path)
        with _client_lock:
            if self._client_generation == _client_generations.get(key, 0):
                now = time.monotonic()
                if now - _last_reopen.get(key, float("-inf")) < _REOPEN_MIN_INTERVAL_SECONDS:
                    return False
                _last_reopen[key] = now
                identifier = self._client._identifier
                SharedSystemClient._identifier_to_system.pop(identifier, None)
                SharedSystemClient._identifier_to_refcount.pop(identifier, None)
                _client_generations[key] = self._client_generation + 1
            self._connect_to_current_client(key)
        return True

    def _get_or_create_collection(self):
        """Create the collection with explicit HNSW settings (or open the existing one).

        ``ef_search`` is the main recall/latency knob: at 50k vectors, 10 gave ~0.74
        recall@10 and 100-200 gave 0.996-1.0 at the same ~1.4 ms latency. ``max_neighbors``
        and ``ef_construction`` only take effect when a collection is first created.
        """
        return self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._embedding_fn,
            configuration={
                "hnsw": {
                    "space": "cosine",
                    "ef_search": self.hnsw_ef_search,
                    "max_neighbors": self.hnsw_max_neighbors,
                    "ef_construction": self.hnsw_ef_construction,
                }
            },
        )

    def _apply_search_ef(self) -> None:
        """Apply ``ef_search`` to a pre-existing collection created with other settings.

        Chroma loads the index lazily, so this takes effect for an index that has not
        been queried yet in this process (i.e. on startup).
        """
        try:
            current = (self._collection.configuration or {}).get("hnsw", {}).get("ef_search")
            if current is not None and current != self.hnsw_ef_search:
                self._collection.modify(configuration={"hnsw": {"ef_search": self.hnsw_ef_search}})
                logger.info(
                    "Updated ef_search %s -> %s on collection '%s'",
                    current,
                    self.hnsw_ef_search,
                    self.collection_name,
                )
        except Exception:
            logger.debug("Could not update HNSW ef_search", exc_info=True)

    def _collection_call(self, op: Callable[[Any], T]) -> T:
        """Run ``op(collection)`` with retries, surviving a reset done by another replica.

        Resetting the store deletes and recreates the collection under a new ID, which
        leaves every other process holding a handle to a collection that no longer exists.
        """

        if self.backend == "pgvector":
            with _postgres_errors():
                return op(self._collection)

        def attempt() -> T:
            self._follow_reopened_client()
            try:
                return op(self._collection)
            except NotFoundError:
                self._collection = self._get_or_create_collection()
                return op(self._collection)
            except InternalError as exc:
                if _HNSW_READER_ERROR not in str(exc) or not self._reopen_client():
                    raise
                logger.warning(
                    "Reopened the Chroma client for %s after a read failure: %s",
                    self.persist_path,
                    exc,
                )
                return op(self._collection)

        try:
            return retry_with_backoff(attempt, retries=3, backoff_in_seconds=0.5)
        except httpx.TransportError as exc:
            raise VectorStoreUnavailableError(
                f"Lost connection to Chroma: {type(exc).__name__}"
            ) from exc

    def _call(self, method: str, **kwargs: Any) -> Any:
        """Call a method of the collection, with the recovery ``_collection_call`` gives."""
        return self._collection_call(lambda collection: getattr(collection, method)(**kwargs))

    def heartbeat(self) -> None:
        """Raise ``VectorStoreUnavailableError`` unless the database answers right now."""
        if self.backend == "pgvector":
            with _postgres_errors():
                check_postgres(self.postgres_dsn)
            return
        try:
            self._client.heartbeat()
        except (ValueError, httpx.TransportError) as exc:
            raise VectorStoreUnavailableError("Chroma did not answer a heartbeat") from exc

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def add_unsearchable(self, chunks: list[Chunk]) -> int:
        """Store records to fetch by ID, such as parent sections, without embedding them.

        Nothing searches them, and embedding would add to indexing time, so each gets a small
        placeholder vector. They differ per ID, because identical vectors degrade the index.
        """
        vectors = []
        for chunk in chunks:
            rng = np.random.default_rng(zlib.crc32(chunk.chunk_id.encode()))
            vector = rng.standard_normal(_PLACEHOLDER_DIM)
            vectors.append((vector / np.linalg.norm(vector)).tolist())
        return self.add_chunks(chunks, embeddings=vectors)

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]] | None = None) -> int:
        """Add chunks to the vector store. Returns count of added chunks.

        Inserts are split into batches bounded by the Chroma client's
        ``max_batch_size`` (when available) to avoid
        ``InvalidArgumentError`` on large ingestions.
        """
        if not chunks:
            return 0

        records: dict[str, list[Any]] = {
            "ids": [chunk.chunk_id or str(uuid.uuid4()) for chunk in chunks],
            "documents": [chunk.content for chunk in chunks],
            "metadatas": [
                {k: _chroma_value(v) for k, v in chunk.metadata.items()} for chunk in chunks
            ],
        }
        # Without vectors, the collection embeds the documents itself.
        if embeddings is not None:
            records["embeddings"] = embeddings
        batch_size = self._max_batch_size()
        for start in range(0, len(chunks), batch_size):
            batch = {name: rows[start : start + batch_size] for name, rows in records.items()}
            self._call("add", **batch)
        logger.info("Added %d chunks to collection '%s'", len(chunks), self.collection_name)
        return len(chunks)

    def _max_batch_size(self) -> int:
        """Return the maximum number of records the database accepts per add() call."""
        if self.backend == "chroma":
            try:  # an HTTP request in server mode; add() has the retries, so don't fail here
                limit = self._client.get_max_batch_size()
                if limit > 0:  # -1 when the server reports no limit
                    return min(self.ingest_batch_size, limit)
            except Exception:
                logger.debug("get_max_batch_size() failed, using default", exc_info=True)
        return self.ingest_batch_size

    def count(self) -> int:
        """Return the number of chunks in the collection."""
        return self._call("count")

    def version(self) -> str:
        """Identify the latest deletion or reset, by any process.

        Adding chunks doesn't change this, but it does change ``count()``. If neither has
        changed, the collection still holds the same chunks.
        """
        if self.backend == "pgvector":
            return self._call("revision")
        # Fetched again, because our handle doesn't see another process's changes.
        current = self._collection_call(
            lambda _: self._client.get_collection(self.collection_name, self._embedding_fn)
        )
        return f"{current.id}:{(current.metadata or {}).get('revision', '')}"

    def embedding_cache_stats(self) -> dict[str, int]:
        """Return query-embedding cache hit/miss/size counters for this store."""
        return self._embedding_fn.cache_stats()

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def similarity_search(
        self, query: str, k: int = 5, where: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Retrieve top-k chunks most similar to the query.

        Returns a list of dicts with keys: id, document, metadata, score.
        """
        results = self._call(
            "query",
            query_texts=[query],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        rows = zip(
            *(results[key][0] for key in ("ids", "documents", "metadatas", "distances")),
            strict=True,
        )
        return [
            {"id": id_, "document": document, "metadata": metadata, "score": 1.0 - distance}
            for id_, document, metadata, distance in rows
        ]

    def _pages(
        self, page_size: int, include: list[str], where: dict[str, Any] | None = None
    ) -> Iterator[dict[str, Any]]:
        """Yield everything matching ``where``, one ``get()`` result per page.

        Paged because a single unbounded ``get()`` exceeds SQLite's bound-variable limit
        ("too many SQL variables") past ~25-30k chunks, and so callers that only need to
        stream (e.g. building the BM25 index) never hold the full corpus in memory.
        """
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        offset = 0
        while True:
            page = self._call("get", where=where, include=include, limit=page_size, offset=offset)
            if page["ids"]:
                yield page
            if len(page["ids"]) < page_size:
                return
            offset += page_size

    @staticmethod
    def _rows(page: dict[str, Any]) -> list[dict[str, Any]]:
        ids = page["ids"]
        documents = page.get("documents") or [""] * len(ids)
        metadatas = page.get("metadatas") or [{} for _ in ids]
        return [
            {"id": id_, "document": document, "metadata": metadata, "score": 1.0}
            for id_, document, metadata in zip(ids, documents, metadatas, strict=True)
        ]

    def iter_chunks(self, page_size: int = 5000, include_metadata: bool = True):
        """Yield the whole collection in pages (lists of ``{id, document[, metadata]}``)."""
        include = ["documents", "metadatas"] if include_metadata else ["documents"]
        for page in self._pages(page_size, include):
            yield self._rows(page)

    def get_all_chunks(self, page_size: int = 5000) -> list[dict[str, Any]]:
        """Retrieve all chunks into one list (prefer ``iter_chunks`` for large collections)."""
        return [chunk for page in self.iter_chunks(page_size) for chunk in page]

    def _batches_by_id(
        self, ids: list[str], include: list[str], batch_size: int
    ) -> Iterator[dict[str, Any]]:
        for start in range(0, len(ids), batch_size):
            yield self._call("get", ids=ids[start : start + batch_size], include=include)

    def get_chunks(self, ids: list[str], batch_size: int = 500) -> list[dict[str, Any]]:
        """Fetch chunks by ID, in the order requested. Unknown IDs are skipped."""
        batches = self._batches_by_id(ids, ["documents", "metadatas"], batch_size)
        found = {chunk["id"]: chunk for batch in batches for chunk in self._rows(batch)}
        return [found[i] for i in ids if i in found]

    def existing_ids(self, ids: list[str], batch_size: int = 500) -> set[str]:
        """Return which of ``ids`` are already stored."""
        return {i for batch in self._batches_by_id(ids, [], batch_size) for i in batch["ids"]}

    def ids_matching(self, where: dict[str, Any], page_size: int = 5000) -> set[str]:
        """Return the IDs of every chunk matching a metadata filter."""
        return {i for page in self._pages(page_size, [], where) for i in page["ids"]}

    def iter_metadata(self, where: dict[str, Any] | None = None, page_size: int = 5000):
        """Yield the metadata of every chunk matching ``where``, in pages, without the text."""
        for page in self._pages(page_size, ["metadatas"], where):
            yield [dict(metadata or {}) for metadata in page["metadatas"]]

    def near_duplicate_matches(
        self, chunks: list[Chunk], threshold: float, where: dict[str, Any] | None = None
    ) -> dict[str, dict[str, Any]]:
        """Return the best existing semantic match for each sufficiently similar chunk.

        Embeddings are made as one batch, then queried directly so ingest does not make one
        embedding-model call per chunk.  The caller decides whether matching documents should
        be suppressed; this method only reports the evidence.
        """
        if not chunks:
            return {}
        results = self._call(
            "query",
            query_embeddings=self._embedding_fn.embed_document([c.content for c in chunks]),
            n_results=1,
            where=where,
            include=["metadatas", "distances"],
        )
        matches: dict[str, dict[str, Any]] = {}
        rows = zip(chunks, results["ids"], results["metadatas"], results["distances"], strict=True)
        for chunk, ids, metadatas, distances in rows:
            if ids and (score := 1.0 - float(distances[0])) >= threshold:
                matches[chunk.chunk_id] = {
                    "id": ids[0],
                    "metadata": metadatas[0],
                    "score": score,
                }
        return matches

    def has_paged_chunks(self, where: dict[str, Any] | None = None) -> bool:
        """Whether any chunk matching ``where`` records the page it came from."""
        paged = where or {"page": {"$gte": 1}}
        return bool(self._call("get", where=paged, include=[], limit=1)["ids"])

    # ------------------------------------------------------------------
    # Management
    # ------------------------------------------------------------------

    def delete_collection(self) -> None:
        """Delete the entire collection."""
        if self.backend == "pgvector":
            self._call("delete")
            return

        def _delete():
            self._client.delete_collection(self.collection_name)
            self._collection = self._get_or_create_collection()

        retry_with_backoff(_delete, retries=3, backoff_in_seconds=0.5)
        logger.info("Deleted and recreated collection '%s'", self.collection_name)

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        """Remove specific chunks by ID."""
        if self.backend == "pgvector":  # records its new revision in the same transaction
            self._call("delete", ids=chunk_ids)
            return
        # Before, in case this stops halfway; after, for anyone who read the chunks in between.
        self._call("modify", metadata={"revision": uuid.uuid4().hex})
        self._call("delete", ids=chunk_ids)
        self._call("modify", metadata={"revision": uuid.uuid4().hex})


class _ChromaEmbeddingFunction:
    """Adapter so ChromaDB can use sentence-transformers models.

    Instances sharing the same model_name reuse the same underlying
    SentenceTransformer object via _EMBEDDING_MODEL_CACHE, so multiple
    VectorStore instances (e.g. per language) don't duplicate model memory.
    """

    def __init__(
        self,
        model_name: str,
        query_cache_size: int = 256,
        shared_cache: RedisEmbeddingCache | None = None,
    ) -> None:
        self.model_name = model_name
        self._model: Any = None
        self._query_cache_size = query_cache_size
        self._shared_cache = shared_cache
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0
        self._cache_lock = threading.Lock()

    # ChromaDB >= 0.6 calls these methods to detect the embedding function's
    # capabilities and bypass the "legacy" serialization code path.
    def supported_spaces(self) -> list[str]:
        return ["cosine", "l2", "ip"]

    def default_space(self) -> str:
        return "cosine"

    def get_config(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    @classmethod
    def build_from_config(cls, config: dict[str, Any]) -> _ChromaEmbeddingFunction:
        return cls(model_name=config.get("model_name", "sentence-transformers/all-MiniLM-L6-v2"))

    @staticmethod
    def name() -> str:
        return "sentence-transformers"

    @staticmethod
    def is_legacy() -> bool:
        return False

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        with _EMBEDDING_MODEL_LOCK:
            self._load_model()

    def _load_model(self) -> None:
        if self.model_name in _EMBEDDING_MODEL_CACHE:
            self._model = _EMBEDDING_MODEL_CACHE[self.model_name]
            logger.debug("Reusing cached embedding model: %s", self.model_name)
            return

        try:
            import torch

            torch.set_num_threads(1)
            logger.info("Constraining PyTorch to 1 CPU thread.")
        except ImportError:
            pass

        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model: %s", self.model_name)
        model = SentenceTransformer(self.model_name)
        _EMBEDDING_MODEL_CACHE[self.model_name] = model
        self._model = model

    @staticmethod
    def _as_arrays(vectors: list[list[float]]) -> list[np.ndarray]:
        """Chroma's HTTP client calls ``.tolist()`` on each embedding, so a server-mode
        query (``RAG_CHROMA_HOST``) fails on plain lists. The embedded client accepts both."""
        return [np.asarray(v, dtype=np.float32) for v in vectors]

    def embed_query(self, input: list[str]) -> list[np.ndarray]:
        """Embed queries for retrieval (ChromaDB >= 0.5).

        Repeated or paraphrased queries (common across eval runs and demos)
        hit an in-process LRU cache instead of re-running the embedding
        model. Document embedding (``embed_document``) intentionally does
        not use this cache — corpus text is rarely repeated and caching it
        would grow unbounded with ingestion volume.
        """
        if self._query_cache_size <= 0:
            return self._as_arrays(self._encode(input))

        results: dict[str, list[float]] = {}
        for text in input:
            with self._cache_lock:
                vector = self._query_cache.get(text)
            if vector is None and self._shared_cache is not None:
                vector = self._shared_cache.get(text)
            if vector is not None:
                results[text] = vector
        misses = [text for text in input if text not in results]
        if misses:
            for text, vector in zip(misses, self._encode(misses), strict=True):
                results[text] = vector
                if self._shared_cache is not None:
                    self._shared_cache.set(text, vector)
        with self._cache_lock:
            self._cache_hits += len(input) - len(misses)
            self._cache_misses += len(misses)
            for text in input:
                self._remember(text, results[text])
        return self._as_arrays([results[text] for text in input])

    def _remember(self, text: str, vector: list[float]) -> None:
        """Update the local LRU while the caller holds ``_cache_lock``."""
        self._query_cache[text] = vector
        self._query_cache.move_to_end(text)
        if len(self._query_cache) > self._query_cache_size:
            self._query_cache.popitem(last=False)

    def cache_stats(self) -> dict[str, int]:
        """Return query-embedding cache hit/miss/current-size counters."""
        with self._cache_lock:
            return {
                "hits": self._cache_hits,
                "misses": self._cache_misses,
                "size": len(self._query_cache),
            }

    def embed_document(self, input: list[str]) -> list[np.ndarray]:
        """Embed documents for indexing (ChromaDB >= 0.5)."""
        return self._as_arrays(self._encode(input))

    def __call__(self, input: list[str]) -> list[np.ndarray]:
        """Fallback for older ChromaDB versions that call the object directly."""
        return self._as_arrays(self._encode(input))

    def _encode(self, input: list[str]) -> list[list[float]]:
        """Core encoding logic shared by all entry points."""
        self._lazy_load()
        if self._model is None:
            raise RuntimeError(f"Embedding model '{self.model_name}' failed to load")
        embeddings = self._model.encode(input, show_progress_bar=False)
        return [emb.tolist() for emb in embeddings]
