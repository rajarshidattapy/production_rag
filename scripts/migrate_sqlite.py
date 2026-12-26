"""Copy legacy application state into an empty PostgreSQL database."""

from __future__ import annotations

import argparse
import sqlite3
from collections.abc import Iterator
from contextlib import ExitStack, closing
from pathlib import Path

from psycopg import sql

from src.chat.store import ChatStore
from src.config import settings
from src.database import connect
from src.ingestion.jobs import IngestJobStore
from src.prompt_management import PromptStore

_CHAT_TABLES = {
    "users": "id username password_hash created_at failed_logins locked_until",
    "sessions": "token_hash user_id created_at expires_at",
    "chats": "id user_id title files created_at updated_at import_id",
    "messages": "id chat_id role text citations healing created_at",
    "ingest_jobs": "id status user_id created_at updated_at payload",
}
_PROMPT_TABLES = {
    "prompt_versions": "name hash prompt required_fields created_at created_by",
    "active_prompts": "name hash updated_at updated_by",
    "prompt_activations": "id name from_hash to_hash action actor created_at",
}


def _batches(cursor: sqlite3.Cursor) -> Iterator[list[tuple]]:
    while rows := cursor.fetchmany(1000):
        yield rows


def migrate(dsn: str | None, chat_db: Path | None, prompt_db: Path | None) -> dict[str, int]:
    sources = [(chat_db, _CHAT_TABLES), (prompt_db, _PROMPT_TABLES)]
    if not any(path for path, _ in sources):
        raise ValueError("Specify at least one SQLite source.")

    totals: dict[str, int] = {}
    with ExitStack() as stack:
        inputs = []
        for path, tables in sources:
            if path is not None:
                reader = stack.enter_context(
                    closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))
                )
                reader.execute("BEGIN")
                inputs.append((reader, tables))
        if chat_db is not None:
            ChatStore(dsn)
            IngestJobStore(dsn)
        if prompt_db is not None:
            PromptStore(dsn)

        with connect(dsn) as conn:
            targets = [name for _, tables in inputs for name in tables]
            conn.execute(
                sql.SQL("LOCK TABLE {} IN SHARE ROW EXCLUSIVE MODE").format(
                    sql.SQL(", ").join(map(sql.Identifier, targets))
                )
            )
            for name in targets:
                exists = conn.execute(
                    sql.SQL("SELECT 1 FROM {} LIMIT 1").format(sql.Identifier(name))
                ).fetchone()
                if exists:
                    raise ValueError(f"PostgreSQL table {name} must be empty before importing.")

            for reader, tables in inputs:
                present = {
                    row[0]
                    for row in reader.execute("SELECT name FROM sqlite_master WHERE type='table'")
                }
                if not present.intersection(tables):
                    raise ValueError("A SQLite source contains none of the expected tables.")
                for name, fields in tables.items():
                    if name not in present:
                        continue
                    columns = fields.split()
                    # Names and columns come exclusively from the fixed maps above.
                    rows = reader.execute(f"SELECT {', '.join(columns)} FROM {name}")
                    statement = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
                        sql.Identifier(name),
                        sql.SQL(", ").join(map(sql.Identifier, columns)),
                        sql.SQL(", ").join(sql.Placeholder() for _ in columns),
                    )
                    totals[name] = 0
                    for batch in _batches(rows):
                        conn.cursor().executemany(statement, batch)
                        totals[name] += len(batch)
                    if name in ("messages", "prompt_activations") and totals[name]:
                        conn.execute(
                            sql.SQL(
                                "SELECT setval(pg_get_serial_sequence(%s, 'id'), max(id)) FROM {}"
                            ).format(sql.Identifier(name)),
                            (name,),
                        )
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat-db", type=Path, help="Legacy chat.db backup")
    parser.add_argument("--prompt-db", type=Path, help="Legacy prompts.db backup")
    args = parser.parse_args()
    try:
        totals = migrate(settings.postgres_dsn, args.chat_db, args.prompt_db)
    except (ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"Migration failed: {exc}\n")
    for table, count in totals.items():
        print(f"{table}: {count} rows copied")


if __name__ == "__main__":
    main()
