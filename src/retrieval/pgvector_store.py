"""PostgreSQL collections with filtered, exact cosine search via pgvector."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from psycopg.types.json import Jsonb

from src.database import connect, initialize_schema

_SCHEMA = """
CREATE TABLE IF NOT EXISTS rag_vectors (
    collection TEXT NOT NULL,
    id TEXT NOT NULL,
    document TEXT NOT NULL,
    metadata JSONB NOT NULL,
    embedding vector NOT NULL,
    PRIMARY KEY (collection, id)
);
CREATE TABLE IF NOT EXISTS rag_vector_revisions (
    collection TEXT PRIMARY KEY,
    revision UUID NOT NULL
);
"""
_COMPARISONS = {"$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}


def _metadata_filter(where: dict[str, Any] | None) -> tuple[str, list[Any]]:
    """Translate the Chroma-style filter vocabulary using bound JSON and field names."""
    clauses: list[str] = []
    params: list[Any] = []
    for field, value in (where or {}).items():
        if field in ("$and", "$or"):
            branches = [_metadata_filter(part) for part in value]
            if not branches:
                raise ValueError(f"{field} requires at least one filter")
            joiner = " AND " if field == "$and" else " OR "
            clauses.append("(" + joiner.join(clause for clause, _ in branches) + ")")
            params.extend(param for _, args in branches for param in args)
            continue
        operators = value if isinstance(value, dict) else {"$eq": value}
        for operator, operand in operators.items():
            if operator in ("$eq", "$ne"):
                comparison = "=" if operator == "$eq" else "IS DISTINCT FROM"
                clauses.append(f"(metadata ? %s::text AND (metadata -> %s::text) {comparison} %s)")
                params.extend((field, field, Jsonb(operand)))
            elif operator in ("$in", "$nin"):
                comparison = "= ANY" if operator == "$in" else "<> ALL"
                clauses.append(f"(metadata -> %s::text) {comparison}(%s::jsonb[])")
                params.extend((field, [Jsonb(item) for item in operand]))
            elif operator in _COMPARISONS:
                comparison = _COMPARISONS[operator]
                clauses.append(
                    f"(jsonb_typeof(metadata -> %s::text) = 'number' "
                    f"AND (metadata -> %s::text) {comparison} %s)"
                )
                params.extend((field, field, Jsonb(operand)))
            elif operator in ("$contains", "$not_contains"):
                predicate = "((metadata -> %s::text) @> %s)"
                clauses.append(f"NOT {predicate}" if operator == "$not_contains" else predicate)
                params.extend((field, Jsonb([operand])))
            else:
                raise ValueError(f"Unsupported metadata operation: {operator}")
    return " AND ".join(clauses) or "TRUE", params


def _vector_text(values: Sequence[float]) -> str:
    return json.dumps([float(value) for value in values], allow_nan=False, separators=(",", ":"))


class PgVectorCollection:
    """Collection operations consumed by the shared VectorStore."""

    def __init__(self, dsn: str | None, name: str, embedding_function: Any) -> None:
        self.dsn = dsn
        self.name = name
        self.embedding_function = embedding_function
        initialize_schema(dsn, _SCHEMA)
        with connect(dsn) as conn:
            conn.execute(
                "INSERT INTO rag_vector_revisions VALUES (%s, gen_random_uuid()) "
                "ON CONFLICT DO NOTHING",
                (name,),
            )

    def add(self, *, ids, documents, metadatas, embeddings=None) -> None:
        if embeddings is None:
            embeddings = self.embedding_function.embed_document(documents)
        dimensions = {len(vector) for vector in embeddings}
        if len(dimensions) != 1:
            raise ValueError("Each batch must use a single embedding dimension.")
        dimension = dimensions.pop()
        values = [
            (self.name, id_, document, Jsonb(metadata), _vector_text(vector))
            for id_, document, metadata, vector in zip(
                ids, documents, metadatas, embeddings, strict=True
            )
        ]
        with connect(self.dsn) as conn:
            # Different collections may use different dimensions (for example, parent records).
            # Lock the collection while checking its established dimension and adding the batch.
            conn.execute("SELECT pg_advisory_xact_lock(192144983, hashtext(%s))", (self.name,))
            stored = conn.execute(
                "SELECT vector_dims(embedding) AS dimension FROM rag_vectors "
                "WHERE collection = %s LIMIT 1",
                (self.name,),
            ).fetchone()
            if stored is not None and stored["dimension"] != dimension:
                raise ValueError(f"Embedding dimension does not match collection {self.name!r}.")
            conn.cursor().executemany(
                "INSERT INTO rag_vectors (collection, id, document, metadata, embedding) "
                "VALUES (%s, %s, %s, %s, %s::vector) ON CONFLICT (collection, id) DO NOTHING",
                values,
            )

    def revision(self) -> str:
        """Identify the latest deletion, or this collection's creation before the first one."""
        with connect(self.dsn) as conn:
            row = conn.execute(
                "SELECT revision FROM rag_vector_revisions WHERE collection = %s", (self.name,)
            ).fetchone()
        assert row is not None
        return str(row["revision"])

    def count(self) -> int:
        with connect(self.dsn) as conn:
            row = conn.execute(
                "SELECT count(*) AS count FROM rag_vectors WHERE collection = %s",
                (self.name,),
            ).fetchone()
        assert row is not None
        return int(row["count"])

    def get(self, *, include, ids=None, where=None, limit=None, offset=0) -> dict[str, Any]:
        filter_sql, params = _metadata_filter(where)
        fields = ["id"]
        if "documents" in include:
            fields.append("document")
        if "metadatas" in include:
            fields.append("metadata")
        id_filter = "" if ids is None else " AND id = ANY(%s::text[])"
        if ids is not None:
            params.append(ids)
        with connect(self.dsn) as conn:
            rows = conn.execute(
                f"SELECT {', '.join(fields)} FROM rag_vectors "
                f"WHERE collection = %s AND ({filter_sql}){id_filter} "
                "ORDER BY id LIMIT %s OFFSET %s",
                (self.name, *params, limit, offset),
            ).fetchall()
        return {
            "ids": [row["id"] for row in rows],
            "documents": [row["document"] for row in rows] if "documents" in include else None,
            "metadatas": [row["metadata"] for row in rows] if "metadatas" in include else None,
        }

    def query(
        self, *, n_results, include, where=None, query_texts=None, query_embeddings=None
    ) -> dict[str, Any]:
        if query_embeddings is None:
            query_embeddings = self.embedding_function.embed_query(query_texts)
        filter_sql, params = _metadata_filter(where)
        batch: dict[str, list[list[Any]]] = {"ids": []}
        fields = {"documents": "document", "metadatas": "metadata", "distances": "distance"}
        for key in include:
            batch[key] = []
        with connect(self.dsn) as conn:
            for vector in query_embeddings:
                rows = conn.execute(
                    "SELECT id, document, metadata, embedding <=> %s::vector AS distance "
                    f"FROM rag_vectors WHERE collection = %s AND ({filter_sql}) "
                    "ORDER BY distance, id LIMIT %s",
                    (_vector_text(vector), self.name, *params, n_results),
                ).fetchall()
                batch["ids"].append([row["id"] for row in rows])
                for key in include:
                    batch[key].append([row[fields[key]] for row in rows])
        return batch

    def delete(self, *, ids: list[str] | None = None) -> None:
        with connect(self.dsn) as conn:
            if ids is None:
                conn.execute("DELETE FROM rag_vectors WHERE collection = %s", (self.name,))
            else:
                conn.execute(
                    "DELETE FROM rag_vectors WHERE collection = %s AND id = ANY(%s::text[])",
                    (self.name, ids),
                )
            conn.execute(
                "UPDATE rag_vector_revisions SET revision = gen_random_uuid() "
                "WHERE collection = %s",
                (self.name,),
            )
