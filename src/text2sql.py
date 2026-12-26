"""Explicit, restricted PostgreSQL question answering path."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import psycopg
import sqlglot
from sqlglot import exp

from src.config import settings
from src.generation.llm_client import LLMClient


class SQLQueryError(ValueError):
    """A generated query was rejected."""


def validate_sql(sql: str, tables: set[str]) -> str:
    """Accept one SELECT over explicitly allowed, schema-qualified relations."""
    try:
        statements = sqlglot.parse(sql, read="postgres")
    except sqlglot.errors.SqlglotError as exc:
        raise SQLQueryError("Generated SQL could not be parsed.") from exc
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise SQLQueryError("Only one SELECT statement is allowed.")
    tree = statements[0]
    if any(tree.find(t) for t in (exp.With, exp.Into, exp.Lock, exp.Subquery)):
        raise SQLQueryError("CTEs, subqueries, SELECT INTO and locks are not supported.")
    relations = list(tree.find_all(exp.Table))
    if not relations or any(
        not isinstance(t.this, exp.Identifier)
        or t.catalog
        or not t.db
        or f"{t.db}.{t.name}" not in tables
        for t in relations
    ):
        raise SQLQueryError("Query references a table outside the allowlist.")
    for node in tree.walk():
        if isinstance(node, exp.Func) and not isinstance(
            node, (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max)
        ):
            raise SQLQueryError("SQL function is not allowed.")
        if isinstance(node, (exp.DML, exp.DDL)) and not isinstance(node, exp.Select):
            raise SQLQueryError("Only SELECT is allowed.")
    return tree.sql(dialect="postgres")


async def query_database(question: str) -> dict[str, Any]:
    """Generate SQL from an operator-provided schema and execute it on PostgreSQL."""
    dsn = os.getenv("RAG_TEXT2SQL_DSN", "").strip()
    raw_schema = os.getenv("RAG_TEXT2SQL_SCHEMA", "").strip()
    if not dsn or not raw_schema:
        raise RuntimeError("Text-to-SQL is not configured.")
    if not question.strip() or len(question) > 2000:
        raise SQLQueryError("Question must contain 1 to 2000 characters.")
    try:
        schema = json.loads(raw_schema)
        if (
            not isinstance(schema, dict)
            or not schema
            or any(
                not re.fullmatch(r"[a-z_][a-z0-9_]*\.[a-z_][a-z0-9_]*", key)
                or not isinstance(cols, list)
                or not cols
                or any(
                    not isinstance(col, str) or not re.fullmatch(r"[a-z_][a-z0-9_]*", col)
                    for col in cols
                )
                for key, cols in schema.items()
            )
        ):
            raise ValueError
    except (ValueError, TypeError):
        raise RuntimeError("Invalid Text-to-SQL schema configuration.") from None
    client = LLMClient(provider=settings.llm_provider, model=settings.llm_model)
    sql = await client.complete_async(
        prompt=f"Allowed schema (table: columns): {json.dumps(schema)}\nQuestion: {question}",
        system="Return only one PostgreSQL SELECT using fully qualified allowed tables. "
        "No markdown, CTEs, subqueries, locks, or functions except COUNT, SUM, AVG, MIN, MAX.",
    )
    sql = validate_sql(sql, set(schema))
    # The connection must use an independently restricted role: query validation is
    # defense in depth, not a substitute for database privileges or tenant isolation.
    async with await psycopg.AsyncConnection.connect(dsn, connect_timeout=5) as conn:
        async with conn.cursor() as cur:
            await cur.execute("SET TRANSACTION READ ONLY")
            await cur.execute("SET LOCAL statement_timeout = '5s'")
            await cur.execute("SET LOCAL lock_timeout = '1s'")
            await cur.execute(f"SELECT * FROM ({sql}) AS bounded_result LIMIT 101")
            assert cur.description is not None
            columns = [column.name for column in cur.description]
            rows = await cur.fetchall()
    return {"sql": sql, "columns": columns, "rows": rows[:100], "truncated": len(rows) > 100}
