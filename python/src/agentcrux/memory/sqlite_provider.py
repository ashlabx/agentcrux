"""Memories in a SQLite file, found by the words they contain or by meaning.

By word, a search finds memories that share at least one with the query, those
with more and rarer words first. English word endings are ignored, so
"preferring" finds "prefers", but words that only mean the same aren't found.

By meaning, which needs an embedding provider, a search compares the query with
every memory. Sharing words helps a little, which matters for names and numbers.
Vectors are made by the first search after a memory is added, so adding is quick
and works offline. After a change of model, one search makes all of them again.

The file isn't encrypted. A new one can be read only by your user, on systems
with Unix permissions.
"""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from .._search import SearchIndex, words_table
from .._sqlite import SqliteFile
from ..embedding import EmbeddingProvider
from ..observability import ObservabilityProvider
from .base import Memory, MemoryProvider

SCHEMA = f"""
CREATE TABLE memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL UNIQUE,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL
);
{words_table("memory")}
"""


class SqliteMemoryProvider(MemoryProvider):
    def __init__(
        self,
        path: str | Path = "memories.db",
        *,
        embedding: EmbeddingProvider | None = None,
        observability: ObservabilityProvider | None = None,
    ) -> None:
        self._transaction = SqliteFile(path, schema=SCHEMA, table="memories").transaction
        self._make_index(embedding, observability)

    def _make_index(
        self, embedding: EmbeddingProvider | None, observability: ObservabilityProvider | None
    ) -> None:
        self._index = SearchIndex(
            self._transaction,
            items="memories",
            name="memory",
            embedding=embedding,
            observability=observability,
        )
        self.by_meaning = self._index.by_meaning

    def add(self, text: str, *, source: str = "user") -> Memory:
        text = text.strip()
        if not text:
            raise ValueError("a memory can't be blank")
        now = datetime.now(UTC).isoformat(timespec="microseconds")
        with self._transaction() as db:
            added = db.execute(
                "INSERT INTO memories (text, source, created_at) VALUES (?, ?, ?) "
                "ON CONFLICT (text) DO NOTHING",
                (text, source, now),
            )
            if added.rowcount > 0:
                self._index.add(db, added.lastrowid, text)
            return _read(db, "WHERE text = ?", text)[0]

    def search(self, query: str, limit: int = 5) -> list[Memory]:
        ids = self._index.search(query, limit)
        with self._transaction() as db:
            return [memory for id in ids for memory in _read(db, "WHERE id = ?", id)]

    def recent(self, limit: int = 50) -> list[Memory]:
        with self._transaction() as db:
            return _read(db, "ORDER BY id DESC LIMIT ?", max(limit, 0))

    def delete(self, id: int) -> bool:
        with self._transaction() as db:
            self._index.remove(db, id)
            return db.execute("DELETE FROM memories WHERE id = ?", (id,)).rowcount > 0


def _read(db: sqlite3.Connection, rest: str, *values: object) -> list[Memory]:
    rows = db.execute(f"SELECT id, text, source, created_at FROM memories {rest}", values)
    return [
        Memory(id=id, text=text, source=source, created_at=datetime.fromisoformat(created))
        for id, text, source, created in rows
    ]
