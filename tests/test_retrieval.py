"""Tests for vector store, hybrid retrieval, and re-ranking."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion.chunker import Chunk, Chunker
from src.ingestion.loader import Document
from src.retrieval.vector_store import VectorStore

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def vector_store(temp_chroma_dir: Path) -> VectorStore:
    """Create a temporary VectorStore for testing."""
    return VectorStore(
        collection_name="test_collection",
        persist_path=temp_chroma_dir,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        embedding_dim=384,
    )


def _numbered_chunks(word: str) -> list[Chunk]:
    return [
        Chunk(content=f"{word}{i} text", metadata={"n": i}, chunk_id=f"{word}{i}") for i in range(4)
    ]


@pytest.fixture
def indexed_store(vector_store: VectorStore) -> VectorStore:
    """Pre-populate a vector store with sample chunks."""
    chunker = Chunker(chunk_size=200, chunk_overlap=20)
    docs = [
        Document(
            content="Retrieval-Augmented Generation (RAG) combines information retrieval with text generation.",
            metadata={"source": "doc1.txt", "filename": "doc1.txt"},
            doc_id="doc1",
        ),
        Document(
            content="Hybrid search merges BM25 keyword search with vector similarity search.",
            metadata={"source": "doc2.txt", "filename": "doc2.txt"},
            doc_id="doc2",
        ),
        Document(
            content="A cross-encoder re-ranker jointly encodes query and document for precise relevance scoring.",
            metadata={"source": "doc3.txt", "filename": "doc3.txt"},
            doc_id="doc3",
        ),
    ]
    chunks = chunker.chunk_many(docs)
    vector_store.add_chunks(chunks)
    return vector_store


# ---------------------------------------------------------------------------
# Vector Store Tests
# ---------------------------------------------------------------------------


class TestVectorStore:
    """Tests for the VectorStore class."""

    def test_empty_store_count(self, vector_store: VectorStore) -> None:
        assert vector_store.count() == 0

    def test_add_chunks(self, vector_store: VectorStore) -> None:
        chunker = Chunker(chunk_size=500, chunk_overlap=50)
        doc = Document(
            content="Test content for embedding.",
            doc_id="test_doc",
        )
        chunks = chunker.chunk(doc)
        count = vector_store.add_chunks(chunks)
        assert count >= 1
        assert vector_store.count() >= 1

    def test_similarity_search_returns_results(self, indexed_store: VectorStore) -> None:
        results = indexed_store.similarity_search("What is RAG?", k=2)
        assert len(results) > 0
        assert results[0]["document"]
        assert results[0]["score"] >= 0

    def test_similarity_search_scored_correctly(self, indexed_store: VectorStore) -> None:
        results = indexed_store.similarity_search("RAG generation retrieval", k=3)
        # Ensure scores are in descending order
        scores = [r["score"] for r in results]
        for i in range(len(scores) - 1):
            # Cosine distance 0 = identical -> score 1.0
            assert scores[i] >= scores[i + 1] or abs(scores[i] - scores[i + 1]) < 0.001

    def test_similarity_search_empty_query(self, indexed_store: VectorStore) -> None:
        results = indexed_store.similarity_search("", k=3)
        # Empty query should still return results (just nearest neighbors)
        assert len(results) > 0

    def test_delete_collection(self, vector_store: VectorStore) -> None:
        vector_store.add_chunks(
            [
                type(
                    "obj",
                    (object,),
                    {
                        "chunk_id": "test_id",
                        "content": "test",
                        "doc_id": "d1",
                        "metadata": {"source": "t.txt"},
                    },
                )()
            ]
        )
        assert vector_store.count() > 0
        vector_store.delete_collection()
        assert vector_store.count() == 0

    def test_get_all_chunks(self, indexed_store: VectorStore) -> None:
        all_chunks = indexed_store.get_all_chunks()
        assert len(all_chunks) >= 1
        for chunk in all_chunks:
            assert "id" in chunk
            assert "document" in chunk
            assert "metadata" in chunk

    def test_add_chunks_without_a_reported_batch_limit(
        self, vector_store: VectorStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Chroma's HTTP client reports -1 when the server advertises no limit."""
        from src.ingestion.chunker import Chunk

        monkeypatch.setattr(vector_store._client, "get_max_batch_size", lambda: -1)
        chunks = [
            Chunk(content=f"text {i}", metadata={"source": "t.txt"}, chunk_id=f"id-{i}", doc_id="d")
            for i in range(3)
        ]
        assert vector_store.add_chunks(chunks) == 3
        assert vector_store.count() == 3

    def test_add_chunks_batches_large_inserts(
        self, vector_store: VectorStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """add_chunks should split inserts into multiple batches when the
        chunk count exceeds the max batch size."""
        from src.ingestion.chunker import Chunk

        monkeypatch.setattr(vector_store, "_max_batch_size", lambda: 2)

        chunks = [
            Chunk(
                content=f"content {i}",
                metadata={"source": "t.txt"},
                chunk_id=f"id-{i}",
                doc_id="d1",
            )
            for i in range(5)
        ]

        add_calls: list[int] = []
        original_add = vector_store._collection.add

        def counting_add(*, ids, documents, metadatas):
            add_calls.append(len(ids))
            return original_add(ids=ids, documents=documents, metadatas=metadatas)

        monkeypatch.setattr(vector_store._collection, "add", counting_add)

        count = vector_store.add_chunks(chunks)

        assert count == 5
        assert add_calls == [2, 2, 1]
        assert vector_store.count() == 5

    def test_repeated_query_hits_embedding_cache(
        self, indexed_store: VectorStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A repeated query string should not re-invoke the embedding model."""
        embedding_fn = indexed_store._embedding_fn
        encode_calls: list[list[str]] = []
        original_encode = type(embedding_fn)._encode

        def counting_encode(self, input_texts: list[str]) -> list[list[float]]:
            encode_calls.append(list(input_texts))
            return original_encode(self, input_texts)

        monkeypatch.setattr(type(embedding_fn), "_encode", counting_encode)

        indexed_store.similarity_search("What is RAG?", k=2)
        indexed_store.similarity_search("What is RAG?", k=2)
        indexed_store.similarity_search("A different question entirely", k=2)

        # Two distinct query strings were embedded; the repeat was a cache hit.
        assert len(encode_calls) == 2
        stats = indexed_store.embedding_cache_stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 2
        assert stats["size"] == 2


class TestQueryEmbeddingCache:
    """Unit tests for the LRU query-embedding cache in isolation from Chroma."""

    def _make_fn(self, cache_size: int = 8):
        from src.retrieval.vector_store import _ChromaEmbeddingFunction

        fn = _ChromaEmbeddingFunction(model_name="dummy-model", query_cache_size=cache_size)
        calls: list[list[str]] = []

        def fake_encode(self, input_texts: list[str]) -> list[list[float]]:
            calls.append(list(input_texts))
            return [[float(len(t))] for t in input_texts]

        fn._encode = fake_encode.__get__(fn)  # bind as instance method
        return fn, calls

    def test_identical_query_is_a_cache_hit(self) -> None:
        fn, calls = self._make_fn()

        first = fn.embed_query(["what is rag?"])
        second = fn.embed_query(["what is rag?"])

        assert first == second
        assert calls == [["what is rag?"]]  # only encoded once
        assert fn.cache_stats() == {"hits": 1, "misses": 1, "size": 1}

    def test_embeddings_are_numpy_arrays_for_server_mode(self) -> None:
        """Chroma's HttpClient calls .tolist() on embeddings; plain lists break server mode."""
        import numpy as np

        for cache_size in (0, 8):
            fn, _ = self._make_fn(cache_size=cache_size)
            for vectors in (fn.embed_query(["q"]), fn.embed_document(["d"]), fn(["d"])):
                assert all(isinstance(v, np.ndarray) and v.dtype == np.float32 for v in vectors)

    def test_distinct_queries_are_cache_misses(self) -> None:
        fn, calls = self._make_fn()

        fn.embed_query(["question one"])
        fn.embed_query(["question two"])

        assert calls == [["question one"], ["question two"]]
        assert fn.cache_stats() == {"hits": 0, "misses": 2, "size": 2}

    def test_cache_evicts_least_recently_used_beyond_maxsize(self) -> None:
        fn, calls = self._make_fn(cache_size=2)

        fn.embed_query(["a"])
        fn.embed_query(["b"])
        fn.embed_query(["c"])  # evicts "a" (least recently used)
        fn.embed_query(["a"])  # miss again — was evicted

        assert calls == [["a"], ["b"], ["c"], ["a"]]
        assert fn.cache_stats()["size"] == 2

    def test_cache_size_zero_disables_caching(self) -> None:
        fn, calls = self._make_fn(cache_size=0)

        fn.embed_query(["repeat"])
        fn.embed_query(["repeat"])

        assert calls == [["repeat"], ["repeat"]]
        assert fn.cache_stats() == {"hits": 0, "misses": 0, "size": 0}

    def test_document_embedding_does_not_use_query_cache(self) -> None:
        fn, calls = self._make_fn()

        fn.embed_document(["same text"])
        fn.embed_document(["same text"])

        assert calls == [["same text"], ["same text"]]  # not deduped
        assert fn.cache_stats() == {"hits": 0, "misses": 0, "size": 0}


# ---------------------------------------------------------------------------
# Hybrid & Reranker Tests (Phase 2)
# ---------------------------------------------------------------------------


class TestHybridRetrieval:
    """Tests for hybrid (BM25 + vector) retrieval."""

    def test_hybrid_search_importable(self) -> None:
        from src.retrieval.hybrid import HybridRetriever

        assert HybridRetriever is not None

    def test_hybrid_search_invalid_alpha(self, indexed_store: VectorStore) -> None:
        from src.retrieval.hybrid import HybridRetriever

        with pytest.raises(ValueError, match="alpha"):
            HybridRetriever(indexed_store, alpha=1.5)

    def test_hybrid_build_index(self, indexed_store: VectorStore) -> None:
        from src.retrieval.hybrid import HybridRetriever

        hybrid = HybridRetriever(indexed_store, alpha=0.6)
        hybrid.build_index()
        assert hybrid._bm25 is not None

    def test_hybrid_search_basic(self, indexed_store: VectorStore) -> None:
        from src.retrieval.hybrid import HybridRetriever

        hybrid = HybridRetriever(indexed_store, alpha=0.6)
        hybrid.build_index()
        results = hybrid.search("RAG generation", k=3)
        assert len(results) > 0
        for r in results:
            assert "score" in r
            assert 0 <= r["score"] <= 1

    def test_hybrid_search_empty(self, indexed_store: VectorStore) -> None:
        from src.retrieval.hybrid import HybridRetriever

        hybrid = HybridRetriever(indexed_store, alpha=0.6)
        hybrid.build_index()
        results = hybrid.search("xyznonexistent12345", k=3)
        # Still ok - can return results
        assert isinstance(results, list)


class TestReranker:
    """Tests for cross-encoder re-ranker."""

    def test_reranker_importable(self) -> None:
        from src.retrieval.reranker import CrossEncoderReranker

        assert CrossEncoderReranker is not None

    def test_reranker_empty_results(self) -> None:
        from src.retrieval.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker()
        results = reranker.rerank("test query", [])
        assert results == []

    def test_reranker_real_predict_mocked(self) -> None:
        """Verify cross-encoder re-ranking sorting and scoring with mock model prediction."""
        from unittest.mock import MagicMock, patch

        from src.retrieval.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker()
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.85, 0.42]

        with patch("sentence_transformers.CrossEncoder", return_value=mock_model):
            results = [
                {"document": "Doc 1", "id": "1"},
                {"document": "Doc 2", "id": "2"},
            ]
            reranked = reranker.rerank("query", results, top_k=2)
            assert len(reranked) == 2
            assert reranked[0]["rerank_score"] == 0.85
            assert reranked[1]["rerank_score"] == 0.42

    def test_reranker_import_error(self) -> None:
        """Verify cross-encoder raises ImportError when sentence-transformers is missing."""
        from unittest.mock import patch

        from src.retrieval.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker()
        with patch.dict("sys.modules", {"sentence_transformers": None}):
            with pytest.raises(ImportError, match="sentence-transformers is required"):
                reranker.rerank("query", [{"document": "test"}])

    def test_hybrid_auto_rebuild_on_change(self, indexed_store: VectorStore) -> None:
        """Verify BM25 index automatically rebuilds when database count changes."""
        from src.retrieval.hybrid import HybridRetriever

        hybrid = HybridRetriever(indexed_store, alpha=0.6)
        hybrid.build_index()
        initial_length = len(hybrid._corpus_ids)

        # Ingest a new chunk to change vector store count
        chunker = Chunker(chunk_size=200, chunk_overlap=20)
        indexed_store.add_chunks(
            chunker.chunk(
                Document(
                    content="Completely new text for checking BM25 auto-rebuild functionality.",
                    doc_id="new_doc",
                )
            )
        )

        # Search should trigger auto-rebuild
        hybrid.search("BM25 auto-rebuild", k=3)
        assert len(hybrid._corpus_ids) == initial_length + 1

    def test_hybrid_incremental_add_matches_full_rebuild(self, indexed_store: VectorStore) -> None:
        """Appending chunks must give the same BM25 results as rebuilding from scratch."""
        from src.retrieval.hybrid import HybridRetriever

        live = HybridRetriever(indexed_store, alpha=0.6)
        live.build_index()

        new_chunks = Chunker(chunk_size=200, chunk_overlap=20).chunk_many(
            [
                Document(
                    content="Sparse retrieval with BM25 ranks keyword matches by term frequency.",
                    metadata={"source": "n1.txt", "filename": "n1.txt", "page": 3},
                    doc_id="n1",
                ),
                Document(
                    content="Dense retrieval embeds queries and documents into one vector space.",
                    metadata={"source": "n2.txt", "filename": "n2.txt"},
                    doc_id="n2",
                ),
            ]
        )
        indexed_store.add_chunks(new_chunks)
        assert live.add_chunks(new_chunks) is True
        assert live.add_chunks(new_chunks) is True  # re-adding known IDs is a no-op
        assert len(live._corpus_ids) == indexed_store.count()

        fresh = HybridRetriever(
            indexed_store, alpha=0.6, persist_path=live.persist_path.parent / "fresh.json"
        )
        fresh.build_index()

        for query in ["BM25 keyword term frequency", "vector space embeds", "RAG generation"]:
            a = live._bm25_search(query, k=5)
            b = fresh._bm25_search(query, k=5)
            assert [r["id"] for r in a] == [r["id"] for r in b]
            assert [r["score"] for r in a] == [r["score"] for r in b]
            # Metadata is stringified like Chroma's, so results are identical either way.
            assert [r["metadata"] for r in a] == [r["metadata"] for r in b]

    def test_hybrid_add_chunks_without_index_invalidates(self, indexed_store: VectorStore) -> None:
        """With no live index there is nothing to append to; fall back to a lazy rebuild."""
        from src.retrieval.hybrid import HybridRetriever

        hybrid = HybridRetriever(indexed_store, alpha=0.6)
        chunk = Chunker(chunk_size=200, chunk_overlap=20).chunk(
            Document(content="Late arriving text.", metadata={"source": "x.txt"}, doc_id="x")
        )
        assert hybrid.add_chunks(chunk) is False
        assert hybrid._stale is True

    def test_inverted_bm25_matches_rank_bm25(self) -> None:
        """The inverted index must score exactly like rank_bm25.BM25Okapi, incl. IDF floor."""
        import random

        import numpy as np

        from src.retrieval.hybrid import _InvertedBM25

        BM25Okapi = pytest.importorskip("rank_bm25").BM25Okapi  # reference implementation

        rng = random.Random(3)
        common = ["the", "of", "and"]  # in >half the docs -> negative IDF -> epsilon floor
        vocab = [f"t{i}" for i in range(300)]
        corpus = [
            [rng.choice(common) for _ in range(rng.randint(0, 5))]
            + [rng.choice(vocab) for _ in range(rng.randint(0, 40))]
            for _ in range(400)
        ]
        reference = BM25Okapi(corpus)
        inverted = _InvertedBM25(corpus[:300])
        inverted.add_documents(corpus[300:])  # appended, not built in one go

        for query in (
            ["the", "t5"],
            ["t1", "t1", "t2"],
            ["of", "and", "t7", "zzz"],
            ["missing"],
            [],
        ):
            np.testing.assert_allclose(
                inverted.get_scores(query), reference.get_scores(query), rtol=1e-9, atol=1e-12
            )

    def test_hybrid_journal_survives_restart(
        self, indexed_store: VectorStore, tmp_path: Path
    ) -> None:
        """Chunks appended after the base file was written are replayed on load."""
        from src.retrieval.hybrid import HybridRetriever

        persist = tmp_path / "bm25.json"
        live = HybridRetriever(indexed_store, alpha=0.6, persist_path=persist)
        live.build_index()
        base_size = persist.stat().st_size

        new_chunks = Chunker(chunk_size=200, chunk_overlap=20).chunk_many(
            [
                Document(
                    content="Journaled text about quantization and vector compression.",
                    metadata={"source": "j.txt", "filename": "j.txt"},
                    doc_id="j",
                )
            ]
        )
        indexed_store.add_chunks(new_chunks)
        assert live.add_chunks(new_chunks) is True
        assert persist.stat().st_size == base_size  # base untouched; only the journal grew
        assert live._delta_path.exists()

        restarted = HybridRetriever(indexed_store, alpha=0.6, persist_path=persist)
        assert restarted._load_index() is True
        assert restarted._corpus_ids == live._corpus_ids
        hit = restarted._bm25_search("quantization compression", k=1)[0]
        assert hit["metadata"]["filename"] == "j.txt"

        # A torn final line (crash mid-write) is ignored; the count check then rebuilds.
        with open(live._delta_path, "a", encoding="utf-8") as f:
            f.write('{"id": "torn", "text": "half wri')
        again = HybridRetriever(indexed_store, alpha=0.6, persist_path=persist)
        assert again._load_index() is True
        assert "torn" not in again._corpus_ids

        # A full rebuild folds the journal back into the base file.
        live.build_index()
        assert not live._delta_path.exists()

    def test_hybrid_index_persistence(self, indexed_store: VectorStore, tmp_path: Path) -> None:
        """Verify BM25 index can be saved to and loaded from disk (JSON format)."""
        from unittest.mock import patch

        from src.retrieval.hybrid import HybridRetriever

        persist_file = tmp_path / "bm25.json"

        # 1. Build and save
        hybrid1 = HybridRetriever(indexed_store, alpha=0.6, persist_path=persist_file)
        hybrid1.build_index()
        assert persist_file.exists()
        initial_ids = hybrid1._corpus_ids
        assert len(initial_ids) > 0

        # 2. Load from disk and verify build_index is bypassed
        hybrid2 = HybridRetriever(indexed_store, alpha=0.6, persist_path=persist_file)

        with patch.object(hybrid2, "build_index", wraps=hybrid2.build_index) as mock_build:
            results = hybrid2.search("RAG combinations", k=2)
            assert len(results) > 0
            # Ensure build_index was NOT called because index was loaded from disk
            mock_build.assert_not_called()
            assert hybrid2._corpus_ids == initial_ids
            assert hybrid2._bm25 is not None

    @pytest.mark.parametrize("held", ["in memory", "on disk"])
    @pytest.mark.parametrize("change", ["reset", "replace"])
    @pytest.mark.parametrize("backend", ["chroma", "pgvector"])
    def test_hybrid_rebuilds_when_another_process_swaps_in_as_many_chunks(
        self, tmp_path: Path, postgres_dsn: str, backend: str, change: str, held: str
    ) -> None:
        """The worker changes the store while the API still has an index of the old chunks."""
        from src.retrieval.hybrid import HybridRetriever

        def open_store() -> VectorStore:
            return VectorStore("swap", tmp_path / "s", backend=backend, postgres_dsn=postgres_dsn)

        api, worker = open_store(), open_store()
        worker.add_unsearchable(_numbered_chunks("kept") + _numbered_chunks("old"))
        hybrid = HybridRetriever(api)
        assert [r["id"] for r in hybrid._bm25_search("old2", k=1)] == ["old2"]

        if change == "reset":
            worker.delete_collection()
            worker.add_unsearchable(_numbered_chunks("kept"))
        worker.add_unsearchable(_numbered_chunks("new"))
        if change == "replace":
            worker.delete_chunks([c.chunk_id for c in _numbered_chunks("old")])
        if held == "on disk":
            hybrid = HybridRetriever(open_store())

        assert [r["id"] for r in hybrid._bm25_search("new2", k=1)] == ["new2"]

    def test_interrupted_deletion_still_changes_the_version(
        self, vector_store: VectorStore
    ) -> None:
        from unittest.mock import patch

        vector_store.add_unsearchable(_numbered_chunks("old"))
        before = vector_store.version()
        delete = type(vector_store._collection).delete

        def delete_then_crash(*args: object, **kwargs: object) -> None:
            delete(*args, **kwargs)
            raise KeyboardInterrupt

        with (
            patch.object(type(vector_store._collection), "delete", delete_then_crash),
            pytest.raises(KeyboardInterrupt),
        ):
            vector_store.delete_chunks(["old1"])

        assert vector_store.count() == 3
        assert vector_store.version() != before

    def test_recreated_pgvector_database_has_another_version(
        self, tmp_path: Path, postgres_dsn: str
    ) -> None:
        from src.database import connect

        def open_store() -> VectorStore:
            return VectorStore("db", tmp_path / "s", backend="pgvector", postgres_dsn=postgres_dsn)

        before = open_store().version()
        assert open_store().version() == before
        with connect(postgres_dsn) as conn:
            conn.execute("DROP TABLE rag_vectors, rag_vector_revisions")
        assert open_store().version() != before

    def test_hybrid_finds_chunks_added_while_its_index_was_built(
        self, tmp_path: Path, postgres_dsn: str
    ) -> None:
        from unittest.mock import patch

        from src.retrieval.hybrid import HybridRetriever

        store = VectorStore("busy", tmp_path / "s", backend="pgvector", postgres_dsn=postgres_dsn)
        store.add_unsearchable(_numbered_chunks("middle"))
        hybrid = HybridRetriever(store)

        def add_between_pages(**options: object):
            for page in VectorStore.iter_chunks(store, page_size=2, **options):
                yield page
                store.add_unsearchable(_numbered_chunks("after")[:2])  # sorts into page one

        with patch.object(store, "iter_chunks", add_between_pages):
            hybrid.build_index()

        assert [r["id"] for r in hybrid._bm25_search("after1", k=1)] == ["after1"]

    @pytest.mark.parametrize("backend", ["chroma", "pgvector"])
    def test_hybrid_does_not_rebuild_after_adding_chunks(
        self, tmp_path: Path, postgres_dsn: str, backend: str
    ) -> None:
        from unittest.mock import patch

        from src.retrieval.hybrid import HybridRetriever

        store = VectorStore("grow", tmp_path / "s", backend=backend, postgres_dsn=postgres_dsn)
        store.add_unsearchable(_numbered_chunks("middle"))
        hybrid = HybridRetriever(store)
        hybrid.build_index()

        for word in ("after", "zulu"):  # IDs that sort before and after the existing ones
            store.add_unsearchable(_numbered_chunks(word))
            assert hybrid.add_chunks(_numbered_chunks(word))

        with patch.object(hybrid, "build_index") as rebuild:
            assert [r["id"] for r in hybrid._bm25_search("after2", k=1)] == ["after2"]
        rebuild.assert_not_called()

    def test_vector_store_http_client(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Verify VectorStore initializes chromadb.HttpClient when chroma_host is provided."""
        from unittest.mock import MagicMock

        import chromadb

        mock_http_client = MagicMock()
        monkeypatch.setattr(chromadb, "HttpClient", mock_http_client)

        _ = VectorStore(
            collection_name="test_http_collection",
            chroma_host="localhost",
            chroma_port=8000,
        )

        mock_http_client.assert_called_once()
        called_kwargs = mock_http_client.call_args[1]
        assert called_kwargs["host"] == "localhost"
        assert called_kwargs["port"] == 8000
