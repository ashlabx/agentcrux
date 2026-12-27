"""Memories in a SQLite file, found by the words they contain.

A search finds memories that share at least one word with the query, those with
more and rarer words first. English word endings are ignored, so "preferring"
finds "prefers", but words that only mean the same aren't found.

The file isn't encrypted. A new one can be read only by your user, on systems
with Unix permissions.
"""

import re
import sqlite3
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

from .._sqlite import SqliteFile
from .base import Memory, MemoryProvider

SCHEMA = """
CREATE TABLE memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL UNIQUE,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE VIRTUAL TABLE memory_words USING fts5 (
    words, tokenize = "porter unicode61 categories 'L* M* N*'"
)
"""

# Scripts written without spaces: Thai to Myanmar, Khmer, Japanese and Chinese.
_UNSPACED = "\u0e00-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0003ffff"
_UNSPACED_RUN = re.compile(f"[{_UNSPACED}]+")

# Enough for a long question. More words would only slow the search down.
_MAX_TERMS = 200


class SqliteMemoryProvider(MemoryProvider):
    def __init__(self, path: str | Path = "memories.db") -> None:
        self._transaction = SqliteFile(path, schema=SCHEMA, table="memories").transaction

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
                words = " ".join(_words(text))
                db.execute(
                    "INSERT INTO memory_words (rowid, words) VALUES (?, ?)",
                    (added.lastrowid, words),
                )
            return _read(db, "WHERE text = ?", text)[0]

    def search(self, query: str, limit: int = 5) -> list[Memory]:
        terms = _terms(query)
        if not terms:
            return []
        with self._transaction() as db:
            return _read(
                db,
                "JOIN memory_words ON memory_words.rowid = id WHERE memory_words MATCH ? "
                "ORDER BY rank, id DESC LIMIT ?",
                " OR ".join(terms),
                max(limit, 0),
            )

    def recent(self, limit: int = 50) -> list[Memory]:
        with self._transaction() as db:
            return _read(db, "ORDER BY id DESC LIMIT ?", max(limit, 0))

    def delete(self, id: int) -> bool:
        with self._transaction() as db:
            db.execute("DELETE FROM memory_words WHERE rowid = ?", (id,))
            return db.execute("DELETE FROM memories WHERE id = ?", (id,)).rowcount > 0


def _read(db: sqlite3.Connection, rest: str, *values: object) -> list[Memory]:
    rows = db.execute(f"SELECT id, text, source, created_at FROM memories {rest}", values)
    return [
        Memory(id=id, text=text, source=source, created_at=datetime.fromisoformat(created))
        for id, text, source, created in rows
    ]


def _words(text: str) -> list[str]:
    """The words in a text. In scripts without spaces, each character is one."""
    kept = "".join(char if unicodedata.category(char)[0] in "LMN" else " " for char in text)
    return _UNSPACED_RUN.sub(lambda run: f" {' '.join(run[0])} ", kept).split()


def _terms(query: str) -> list[str]:
    """What to search for. Single characters say little in scripts without
    spaces, so there each pair of neighbours is a term."""
    terms: dict[str, None] = {}  # a set that keeps its order
    before = None
    for word in _words(query):
        unspaced = _UNSPACED_RUN.fullmatch(word)
        if not unspaced:
            terms[f'"{word}"'] = None
        elif before:
            terms[f'"{before} {word}"'] = None
        before = word if unspaced else None
    if not terms and before:
        terms[f'"{before}"'] = None
    return list(terms)[:_MAX_TERMS]
