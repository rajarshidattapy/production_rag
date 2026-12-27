"""PostgreSQL cutover and pgvector integration regressions."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from scripts.migrate_sqlite import migrate
from src import api
from src.chat.store import ChatStore
from src.config import settings
from src.database import connect
from src.generation.citations import Citation
from src.ingestion.chunker import Chunk
from src.pipeline import RAGPipeline
from src.prompt_management import PromptStore


def test_application_connections_are_reused(postgres_dsn: str) -> None:
    with connect(postgres_dsn) as first:
        first_pid = first.info.backend_pid
    with connect(postgres_dsn) as second:
        assert second.info.backend_pid == first_pid


def test_browser_backend_switch_pins_jobs_and_citations(tmp_path, monkeypatch) -> None:
    api.reset_pipeline()
    monkeypatch.setattr(api, "_publish_ingest_job", lambda _: None)
    client = TestClient(api.app)
    pgvector = {"X-RAG-Vector-Backend": "pgvector"}
    chroma = {"X-RAG-Vector-Backend": "chroma"}
    doc = tmp_path / "sample.txt"
    doc.write_text("Vector databases retrieve passages by comparing document embeddings.")

    try:
        response = client.post("/ingest/async", headers=pgvector, json={"source": str(doc)})
        assert response.status_code == 202
        job_id = response.json()["job_id"]
        api._record_ingest_job(job_id, status="failed")
        retry = client.post(f"/ingest/jobs/{job_id}/retry", headers=chroma)
        assert retry.status_code == 202
        retry_id = retry.json()["job_id"]
        assert api._run_ingest_job(retry_id) == "completed"
        assert client.get(f"/ingest/jobs/{retry_id}").json()["vector_backend"] == "pgvector"
        assert client.get("/stats", headers=pgvector).json()["chunks_in_store"] > 0
        assert client.get("/stats", headers=chroma).json()["chunks_in_store"] == 0
        assert client.get("/stats").json()["chunks_in_store"] == 0

        pg_pipeline = api.get_pipeline("pgvector")
        chunk = pg_pipeline.vector_store.get_all_chunks()[0]
        citation = Citation(chunk["id"], str(doc), doc.name, "Vector databases…")
        monkeypatch.setattr(
            pg_pipeline, "query_async", AsyncMock(return_value=("Answer", [citation]))
        )
        assert (
            client.post(
                "/auth/register", json={"username": "alice", "password": "long enough password"}
            ).status_code
            == 201
        )
        chat_id = client.post("/chats", json={}).json()["id"]
        response = client.post(
            f"/chats/{chat_id}/messages", headers=pgvector, json={"question": "How does it work?"}
        )
        assert response.status_code == 200
        messages = client.get(f"/chats/{chat_id}", headers=chroma).json()["messages"]
        saved = messages[-1]["citations"][0]
        assert saved["vector_backend"] == "pgvector"
        chunk_path = f"/chunks/{saved['chunk_id']}"
        assert client.get(chunk_path, headers=chroma).status_code == 404
        assert client.get(chunk_path, headers=pgvector).json()["text"] == doc.read_text()
        assert client.get("/stats", headers={"X-RAG-Vector-Backend": "other"}).status_code == 422
    finally:
        api.reset_pipeline()


def test_pgvector_search_applies_owner_and_page_filters(
    postgres_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "vector_backend", "pgvector")
    pipeline = RAGPipeline()
    vectors = pipeline.vector_store
    text = "The private passage has matching terms."
    chunks = [
        Chunk(content=text, chunk_id="private", metadata={"owner": "alice", "page": 7}),
        Chunk(content=text, chunk_id="public", metadata={"owner": "", "page": 7}),
        Chunk(content=text, chunk_id="other-page", metadata={"owner": "", "page": 2}),
    ]
    assert vectors.add_chunks(chunks) == 3
    with pytest.raises(ValueError, match="Embedding dimension"):
        vectors.add_chunks(chunks[:1], embeddings=[[1.0, 0.0]])
    where = {"$and": [{"owner": {"$in": [""]}}, {"page": {"$gte": 5}}]}
    assert [row["id"] for row in vectors.similarity_search(text, where=where)] == ["public"]
    assert vectors.ids_matching(where) == {"public"}
    retriever = pipeline._get_hybrid_retriever("en")
    assert [row["id"] for row in retriever.search(text, where=where)] == ["public"]

    parent = Chunk(content="Parent text", chunk_id="parent", metadata={"owner": ""})
    pipeline._get_parent_store().add_unsearchable([parent])
    assert pipeline.get_parents(["parent"])[0]["document"] == "Parent text"
    duplicate = Chunk(content=text, chunk_id="duplicate", metadata={})
    assert vectors.near_duplicate_matches([duplicate], 0.95, where)["duplicate"]["id"] == "public"
    vectors.delete_collection()
    assert RAGPipeline().vector_store.count() == 0
    assert pipeline.get_parents(["parent"])


def test_migration_preserves_message_ids_and_rejects_nonempty_targets(
    postgres_dsn: str, tmp_path: Path
) -> None:
    legacy = tmp_path / "chat.db"
    prompts = tmp_path / "prompts.db"
    with closing(sqlite3.connect(legacy)) as source, source:
        source.executescript(
            """
            CREATE TABLE users (
                id, username, password_hash, created_at, failed_logins, locked_until
            );
            CREATE TABLE chats (id, user_id, title, files, created_at, updated_at, import_id);
            CREATE TABLE messages (id, chat_id, role, text, citations, healing, created_at);
            INSERT INTO users VALUES ('u', 'alice', 'old-hash', 1, 0, 0);
            INSERT INTO chats VALUES ('c', 'u', 'Legacy', '[]', 1, 1, NULL);
            INSERT INTO messages VALUES (42, 'c', 'user', 'Original', '[]', NULL, 1);
            """
        )

    with closing(sqlite3.connect(prompts)) as source, source:
        source.executescript(
            """
            CREATE TABLE prompt_versions (name, hash, prompt, required_fields, created_at, created_by);
            CREATE TABLE active_prompts (name, hash, updated_at, updated_by);
            CREATE TABLE prompt_activations (id, name, from_hash, to_hash, action, actor, created_at);
            INSERT INTO prompt_versions VALUES ('legacy', 'hash', 'Prompt', '[]', 1, 'alice');
            INSERT INTO active_prompts VALUES ('legacy', 'hash', 1, 'alice');
            INSERT INTO prompt_activations VALUES (50, 'legacy', NULL, 'hash', 'initialize', 'alice', 1);
            """
        )
    assert migrate(postgres_dsn, legacy, prompts) == {
        "users": 1,
        "chats": 1,
        "messages": 1,
        "prompt_versions": 1,
        "active_prompts": 1,
        "prompt_activations": 1,
    }
    store = ChatStore(postgres_dsn)
    store.add_exchange("u", "c", "New question", "New answer", [], None)
    with store._connect() as conn:
        rows = conn.execute("SELECT id FROM messages ORDER BY id").fetchall()
    assert [row["id"] for row in rows] == [42, 43, 44]
    assert store.get_chat("other-user", "c") is None
    prompt_store = PromptStore(postgres_dsn)
    current = prompt_store.current("legacy")
    assert current is not None and current.prompt == "Prompt"
    prompt_store.register("new", "Another prompt", ())
    assert prompt_store.history("new")[0].id == 51
    with pytest.raises(ValueError, match="must be empty"):
        migrate(postgres_dsn, legacy, prompts)
