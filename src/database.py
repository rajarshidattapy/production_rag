"""PostgreSQL connections and transactional schema initialization."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg.rows import dict_row

Row = dict[str, Any]


class PostgresUnavailableError(RuntimeError):
    """The configured PostgreSQL service could not be used."""


@contextmanager
def connect(dsn: str | None) -> Iterator[psycopg.Connection[Row]]:
    if not dsn:
        raise PostgresUnavailableError("Configure RAG_POSTGRES_DSN to use PostgreSQL.")
    try:
        with psycopg.connect(dsn, row_factory=dict_row, connect_timeout=5) as conn:
            yield conn
    except psycopg.OperationalError as exc:
        raise PostgresUnavailableError("PostgreSQL connection failed.") from exc


def initialize_schema(dsn: str | None, ddl: str) -> None:
    with connect(dsn) as conn:
        # Serialize CREATE IF NOT EXISTS across independently starting API/worker replicas.
        conn.execute("SELECT pg_advisory_xact_lock(192144981, 1)")
        conn.execute(ddl)


def check_postgres(dsn: str | None) -> None:
    with connect(dsn) as conn:
        conn.execute("SELECT 1")
