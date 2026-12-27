"""PostgreSQL connections and transactional schema initialization."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout

Row = dict[str, Any]


class PostgresUnavailableError(RuntimeError):
    """The configured PostgreSQL service could not be used."""


_pools: dict[str, ConnectionPool[psycopg.Connection[Row]]] = {}
_pool_lock = Lock()


def _get_pool(dsn: str) -> ConnectionPool[psycopg.Connection[Row]]:
    with _pool_lock:
        pool = _pools.get(dsn)
        if pool is None:
            pool = ConnectionPool(
                dsn,
                kwargs={"row_factory": dict_row, "connect_timeout": 5},
                min_size=0,
                max_size=8,
                timeout=5,
                open=True,
            )
            _pools[dsn] = pool
        return pool


def close_postgres_pool(dsn: str) -> None:
    """Release the connections for a database that is no longer in use."""
    with _pool_lock:
        pool = _pools.pop(dsn, None)
    if pool is not None:
        pool.close()


@contextmanager
def connect(dsn: str | None) -> Iterator[psycopg.Connection[Row]]:
    if not dsn:
        raise PostgresUnavailableError("Configure RAG_POSTGRES_DSN to use PostgreSQL.")
    try:
        with _get_pool(dsn).connection() as conn:
            yield conn
    except (psycopg.OperationalError, PoolTimeout) as exc:
        raise PostgresUnavailableError("PostgreSQL connection failed.") from exc


def initialize_schema(dsn: str | None, ddl: str) -> None:
    with connect(dsn) as conn:
        # Serialize CREATE IF NOT EXISTS across independently starting API/worker replicas.
        conn.execute("SELECT pg_advisory_xact_lock(192144981, 1)")
        conn.execute(ddl)


def check_postgres(dsn: str | None) -> None:
    with connect(dsn) as conn:
        conn.execute("SELECT 1")
