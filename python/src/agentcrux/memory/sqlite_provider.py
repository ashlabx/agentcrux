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

import heapq
import re
import sqlite3
import unicodedata
from array import array
from datetime import UTC, datetime
from pathlib import Path

from .._sqlite import SqliteFile
from ..embedding import EmbeddingProvider, similarity
from ..errors import LLMUnavailableError
from ..observability import NoopObservabilityProvider, ObservabilityProvider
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

# Made only when needed, so files from before it existed can be used too. The
# trigger also works in programs that don't search by meaning.
_VECTORS = (
    """CREATE TABLE IF NOT EXISTS memory_vectors (
        memory_id INTEGER NOT NULL,
        embedding_id TEXT NOT NULL,
        vector BLOB NOT NULL,
        PRIMARY KEY (memory_id, embedding_id)
    )""",
    """CREATE TRIGGER IF NOT EXISTS delete_memory_vectors AFTER DELETE ON memories
    BEGIN DELETE FROM memory_vectors WHERE memory_id = OLD.id; END""",
)
# How much the memory that matches the query's words best gains in similarity.
_WORDS_BONUS = 0.05
# Embedding models refuse longer texts, or ignore the rest.
_MAX_EMBEDDED_CHARS = 6_000
_VECTORS_AT_ONCE = 500

# Scripts written without spaces: Thai to Myanmar, Khmer, Japanese and Chinese.
_UNSPACED = "\u0e00-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0003ffff"
_UNSPACED_RUN = re.compile(f"[{_UNSPACED}]+")

# Enough for a long question. More words would only slow the search down.
_MAX_TERMS = 200


class SqliteMemoryProvider(MemoryProvider):
    def __init__(
        self,
        path: str | Path = "memories.db",
        *,
        embedding: EmbeddingProvider | None = None,
        observability: ObservabilityProvider | None = None,
    ) -> None:
        self._transaction = SqliteFile(path, schema=SCHEMA, table="memories").transaction
        self._use_embedding(embedding, observability)

    def _use_embedding(
        self, embedding: EmbeddingProvider | None, observability: ObservabilityProvider | None
    ) -> None:
        self._embedding = embedding
        self._observability = observability or NoopObservabilityProvider()
        self.by_meaning = embedding is not None
        if embedding is not None:
            with self._transaction() as db:
                for statement in _VECTORS:
                    db.execute(statement)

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
        if self._embedding is not None and query.strip() and limit > 0:
            try:
                return self._search_by_meaning(self._embedding, query, limit)
            except LLMUnavailableError as exc:
                self._observability.log_event(
                    "memory.searched_by_word_only", level="WARNING", error=str(exc)
                )
        return self._search_by_word(query, limit)

    def _search_by_word(self, query: str, limit: int) -> list[Memory]:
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

    def _search_by_meaning(
        self, embedding: EmbeddingProvider, query: str, limit: int
    ) -> list[Memory]:
        self._add_missing_vectors(embedding)
        [wanted] = embedding.embed([query[:_MAX_EMBEDDED_CHARS]], query=True).vectors
        terms = _terms(query)
        with self._transaction() as db:
            words: dict[int, float] = {}
            if terms:
                words = dict(
                    db.execute(
                        "SELECT rowid, -rank FROM memory_words WHERE memory_words MATCH ?",
                        (" OR ".join(terms),),
                    ).fetchall()
                )
            best = max(words.values(), default=1)
            vectors = db.execute(
                "SELECT memory_id, vector FROM memory_vectors WHERE embedding_id = ?",
                (embedding.id,),
            )
            scores = {
                id: similarity(wanted, array("f", vector)) + _WORDS_BONUS * words.get(id, 0) / best
                for id, vector in vectors
            }
            top = heapq.nlargest(limit, scores, key=lambda id: (scores[id], id))
            return [_read(db, "WHERE id = ?", id)[0] for id in top]

    def _add_missing_vectors(self, embedding: EmbeddingProvider) -> None:
        while True:
            with self._transaction() as db:
                missing = db.execute(
                    "SELECT id, text FROM memories WHERE id NOT IN "
                    "(SELECT memory_id FROM memory_vectors WHERE embedding_id = ?) LIMIT ?",
                    (embedding.id, _VECTORS_AT_ONCE),
                ).fetchall()
            if not missing:
                return
            # The file isn't locked during the call, so by the end a memory may
            # have been deleted, or given its vector by another program.
            vectors = embedding.embed([text[:_MAX_EMBEDDED_CHARS] for _, text in missing]).vectors
            with self._transaction() as db:
                db.executemany(
                    "INSERT OR IGNORE INTO memory_vectors "
                    "SELECT id, ?, ? FROM memories WHERE id = ?",
                    [
                        (embedding.id, array("f", vector).tobytes(), id)
                        for (id, _), vector in zip(missing, vectors, strict=True)
                    ],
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
