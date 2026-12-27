"""Finds texts in a SQLite database by the words they contain or by meaning.

By word, a search finds texts that share at least one with the query, those with
more and rarer words first. English word endings are ignored.

By meaning, which needs an embedding provider, the query is compared with every
text. Sharing words helps a little, which matters for names and numbers.
"""

import heapq
import re
import sqlite3
import unicodedata
from array import array
from collections.abc import Callable
from contextlib import AbstractContextManager

from .embedding import EmbeddingProvider, similarity
from .errors import LLMUnavailableError
from .observability import NoopObservabilityProvider, ObservabilityProvider

# How much the text that matches the query's words best gains in similarity.
_WORDS_BONUS = 0.05
# Embedding models refuse longer texts, or ignore the rest.
_MAX_EMBEDDED_CHARS = 6_000
# Few enough that little is lost if the program is stopped.
_VECTORS_AT_ONCE = 100

# Scripts written without spaces: Thai to Myanmar, Khmer, Japanese and Chinese.
_UNSPACED = "\u0e00-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0003ffff"
_UNSPACED_RUN = re.compile(f"[{_UNSPACED}]+")

# Enough for a long question. More words would only slow the search down.
_MAX_TERMS = 200


def words_table(name: str) -> str:
    """The SQL that makes the table a SearchIndex keeps its words in."""
    return f"""CREATE VIRTUAL TABLE {name}_words USING fts5 (
    words, tokenize = "porter unicode61 categories 'L* M* N*'"
)"""


class SearchIndex:
    """Searches the `text` column of the table `items`, whose key is `id`.

    `name` is the start of the index's own tables, {name}_words and
    {name}_vectors, and of the event logged when only words can be searched.
    """

    def __init__(
        self,
        transaction: Callable[[], AbstractContextManager[sqlite3.Connection]],
        *,
        items: str,
        name: str,
        embedding: EmbeddingProvider | None,
        observability: ObservabilityProvider | None,
    ) -> None:
        self._transaction = transaction
        self._items = items
        self._name = name
        self._embedding = embedding
        self._observability = observability or NoopObservabilityProvider()
        self.by_meaning = embedding is not None
        if embedding is not None:
            with transaction() as db:
                # Made only when needed, so files from before it existed can be used
                # too. The trigger also works in programs that don't search by meaning.
                db.execute(
                    f"""CREATE TABLE IF NOT EXISTS {name}_vectors (
                        {name}_id INTEGER NOT NULL,
                        embedding_id TEXT NOT NULL,
                        vector BLOB NOT NULL,
                        PRIMARY KEY ({name}_id, embedding_id)
                    )"""
                )
                db.execute(
                    f"""CREATE TRIGGER IF NOT EXISTS delete_{name}_vectors AFTER DELETE ON {items}
                    BEGIN DELETE FROM {name}_vectors WHERE {name}_id = OLD.id; END"""
                )

    def add(self, db: sqlite3.Connection, id: int, text: str) -> None:
        """Call this in the transaction that adds the item."""
        db.execute(
            f"INSERT INTO {self._name}_words (rowid, words) VALUES (?, ?)",
            (id, " ".join(_words(text))),
        )

    def remove(self, db: sqlite3.Connection, id: int) -> None:
        """Call this in the transaction that deletes the item."""
        db.execute(f"DELETE FROM {self._name}_words WHERE rowid = ?", (id,))

    def search(self, query: str, limit: int) -> list[int]:
        """The ids of the items that fit best, best first."""
        if self._embedding is not None and query.strip() and limit > 0:
            try:
                return self._search_by_meaning(self._embedding, query, limit)
            except LLMUnavailableError as exc:
                self._observability.log_event(
                    f"{self._name}.searched_by_word_only", level="WARNING", error=str(exc)
                )
        return self._search_by_word(query, limit)

    def _search_by_word(self, query: str, limit: int) -> list[int]:
        terms = _terms(query)
        if not terms:
            return []
        words = f"{self._name}_words"
        with self._transaction() as db:
            rows = db.execute(
                f"SELECT rowid FROM {words} WHERE {words} MATCH ? "
                "ORDER BY rank, rowid DESC LIMIT ?",
                (" OR ".join(terms), max(limit, 0)),
            )
            return [id for (id,) in rows]

    def _search_by_meaning(self, embedding: EmbeddingProvider, query: str, limit: int) -> list[int]:
        self.add_missing_vectors()
        [wanted] = embedding.embed([query[:_MAX_EMBEDDED_CHARS]], query=True).vectors
        terms = _terms(query)
        with self._transaction() as db:
            shared: dict[int, float] = {}
            if terms:
                words = f"{self._name}_words"
                shared = dict(
                    db.execute(
                        f"SELECT rowid, -rank FROM {words} WHERE {words} MATCH ?",
                        (" OR ".join(terms),),
                    ).fetchall()
                )
            best = max(shared.values(), default=1)
            vectors = db.execute(
                f"SELECT {self._name}_id, vector FROM {self._name}_vectors WHERE embedding_id = ?",
                (embedding.id,),
            )
            scores = {
                id: similarity(wanted, array("f", vector)) + _WORDS_BONUS * shared.get(id, 0) / best
                for id, vector in vectors
            }
        return heapq.nlargest(limit, scores, key=lambda id: (scores[id], id))

    def add_missing_vectors(self) -> None:
        """A search does this too, but it can take long after adding many texts."""
        embedding = self._embedding
        while embedding is not None:
            with self._transaction() as db:
                missing = db.execute(
                    f"SELECT id, text FROM {self._items} WHERE id NOT IN "
                    f"(SELECT {self._name}_id FROM {self._name}_vectors WHERE embedding_id = ?) "
                    "LIMIT ?",
                    (embedding.id, _VECTORS_AT_ONCE),
                ).fetchall()
            if not missing:
                return
            # The file isn't locked during the call, so by the end an item may have
            # been deleted, or given its vector by another program.
            vectors = embedding.embed([text[:_MAX_EMBEDDED_CHARS] for _, text in missing]).vectors
            with self._transaction() as db:
                db.executemany(
                    f"INSERT OR IGNORE INTO {self._name}_vectors "
                    f"SELECT id, ?, ? FROM {self._items} WHERE id = ?",
                    [
                        (embedding.id, array("f", vector).tobytes(), id)
                        for (id, _), vector in zip(missing, vectors, strict=True)
                    ],
                )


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
