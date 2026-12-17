"""Validation and API boundaries for the database query path."""

from unittest.mock import AsyncMock

import pytest

from src.text2sql import SQLQueryError, validate_sql


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM reporting.sales",
        "SELECT * FROM reporting.sales; DROP TABLE reporting.sales",
        "SELECT * FROM private.users",
        "SELECT * FROM sales",
        "SELECT pg_sleep(10) FROM reporting.sales",
        "SELECT * INTO reporting.copy FROM reporting.sales",
        "SELECT * FROM reporting.sales FOR UPDATE",
        "WITH x AS (DELETE FROM reporting.sales RETURNING *) SELECT * FROM x",
        "SELECT * FROM (SELECT * FROM reporting.sales) AS x",
    ],
)
def test_rejects_unsafe_sql(sql):
    with pytest.raises(SQLQueryError):
        validate_sql(sql, {"reporting.sales"})


def test_allows_aggregate():
    assert "COUNT" in validate_sql("SELECT count(*) FROM reporting.sales", {"reporting.sales"})


@pytest.mark.asyncio
async def test_database_query_sets_read_only_limits(monkeypatch):
    from types import SimpleNamespace

    from src import text2sql

    statements = []

    class Cursor:
        description = [SimpleNamespace(name="count")]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def execute(self, statement):
            statements.append(statement)

        async def fetchall(self):
            return [(1,)] * 101

    class Connection:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def cursor(self):
            return Cursor()

    monkeypatch.setenv("RAG_TEXT2SQL_DSN", "postgresql://example/db")
    monkeypatch.setenv("RAG_TEXT2SQL_SCHEMA", '{"reporting.sales":["id"]}')
    monkeypatch.setattr(
        text2sql.psycopg.AsyncConnection, "connect", AsyncMock(return_value=Connection())
    )
    monkeypatch.setattr(
        text2sql.LLMClient,
        "complete_async",
        AsyncMock(return_value="SELECT count(*) FROM reporting.sales"),
    )
    result = await text2sql.query_database("How many?")
    assert statements[0] == "SET TRANSACTION READ ONLY"
    assert "statement_timeout" in statements[1]
    assert statements[-1].endswith("LIMIT 101")
    assert len(result["rows"]) == 100 and result["truncated"]


@pytest.mark.asyncio
async def test_endpoint_requires_api_key_configuration(monkeypatch):
    from fastapi import HTTPException

    from src import api

    monkeypatch.setattr(api, "_RAG_API_KEY", "")
    with pytest.raises(HTTPException) as exc:
        await api.query_sql(api.SQLQueryRequest(question="Sales?"))
    assert exc.value.status_code == 503


@pytest.mark.asyncio
async def test_endpoint_returns_database_evidence(monkeypatch):
    from src import api, text2sql

    monkeypatch.setattr(api, "_RAG_API_KEY", "configured")
    monkeypatch.setattr(
        text2sql,
        "query_database",
        AsyncMock(
            return_value={
                "sql": "SELECT count(*) FROM reporting.sales",
                "columns": ["count"],
                "rows": [(3,)],
                "truncated": False,
            }
        ),
    )
    response = await api.query_sql(api.SQLQueryRequest(question="How many sales?"))
    assert response.rows == [[3]]
    assert response.sql.startswith("SELECT")
