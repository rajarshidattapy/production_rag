"""Durable ingest-job state shared by API and worker processes.

The broker owns delivery; PostgreSQL owns the user-visible job record. Keeping those
responsibilities separate lets API replicas poll and cancel work without sharing
Python memory with the indexing worker.
"""

from __future__ import annotations

import json
import time
from typing import Any

from psycopg import Connection

from src.database import Row, connect, initialize_schema

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ingest_jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    user_id TEXT,
    created_at DOUBLE PRECISION NOT NULL,
    updated_at DOUBLE PRECISION NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ingest_jobs_user_created
    ON ingest_jobs(user_id, created_at DESC);
"""


class IngestJobStore:
    """Durable job records shared across API and worker instances."""

    def __init__(self, dsn: str | None, *, max_jobs: int = 500) -> None:
        self.dsn = dsn
        self.max_jobs = max_jobs
        initialize_schema(dsn, _SCHEMA)

    def _connect(self):
        return connect(self.dsn)

    def put(self, job_id: str, **fields: Any) -> dict[str, Any]:
        """Atomically merge fields into a job, preserving concurrent cancellation flags."""
        record = self._put(job_id, expected_statuses=None, fields=fields)
        assert record is not None
        return record

    def update_if_status(
        self, job_id: str, expected_statuses: set[str], **fields: Any
    ) -> dict[str, Any] | None:
        """Update an existing job only if it still has one of the expected statuses."""
        return self._put(job_id, expected_statuses=expected_statuses, fields=fields)

    def _put(
        self, job_id: str, *, expected_statuses: set[str] | None, fields: dict[str, Any]
    ) -> dict[str, Any] | None:
        now = time.time()
        with self._connect() as connection:
            connection.execute("LOCK TABLE ingest_jobs IN SHARE ROW EXCLUSIVE MODE")
            row = connection.execute(
                "SELECT payload FROM ingest_jobs WHERE id = %s", (job_id,)
            ).fetchone()
            record = json.loads(row["payload"]) if row else {}
            if expected_statuses is not None and record.get("status") not in expected_statuses:
                return None
            record.update(fields)
            status = str(record.get("status", "pending"))
            created_at = float(record.get("created_at", now))
            record["status"] = status
            record["created_at"] = created_at
            connection.execute(
                """
                INSERT INTO ingest_jobs (id, status, user_id, created_at, updated_at, payload)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT(id) DO UPDATE SET
                    status = excluded.status,
                    user_id = excluded.user_id,
                    created_at = excluded.created_at,
                    updated_at = excluded.updated_at,
                    payload = excluded.payload
                """,
                (
                    job_id,
                    status,
                    record.get("user_id"),
                    created_at,
                    now,
                    json.dumps(record, separators=(",", ":")),
                ),
            )
            self._prune(connection)
        return record

    def _prune(self, connection: Connection[Row]) -> None:
        """Bound terminal history without ever dropping queued or running work."""
        row = connection.execute("SELECT count(*) AS count FROM ingest_jobs").fetchone()
        assert row is not None
        count = row["count"]
        excess = max(count - self.max_jobs, 0)
        if excess == 0:
            return
        connection.execute(
            """
            DELETE FROM ingest_jobs WHERE id IN (
                SELECT id FROM ingest_jobs
                WHERE status NOT IN ('pending', 'running', 'publish_failed')
                ORDER BY created_at ASC
                LIMIT %s
            )
            """,
            (excess,),
        )

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT payload FROM ingest_jobs WHERE id = %s", (job_id,)
            ).fetchone()
        return json.loads(row["payload"]) if row else None

    def list_for_user(self, user_id: str, *, limit: int = 50) -> list[tuple[str, dict[str, Any]]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, payload FROM ingest_jobs
                WHERE user_id = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (user_id, limit),
            ).fetchall()
        return [(row["id"], json.loads(row["payload"])) for row in rows]

    def delete(self, job_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM ingest_jobs WHERE id = %s", (job_id,))
