"""The memory interface: keep facts, and find them again in any conversation."""

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class Memory:
    id: int
    text: str
    source: str
    """Who or what it came from, e.g. "user" or "model"."""
    created_at: datetime


class MemoryProvider(ABC):
    """Stores memories: short texts that each make sense on their own.

    memory.add("Sam prefers metric units")
    memory.search("which units?")
    """

    by_meaning = False
    """Whether search() can find a memory that shares no words with the query."""

    @abstractmethod
    def add(self, text: str, *, source: str = "user") -> Memory:
        """Store a memory. If the same text is stored already, that one is
        returned instead, unchanged. Raises ValueError if the text is blank."""

    @abstractmethod
    def search(self, query: str, limit: int = 5) -> list[Memory]:
        """The memories that fit `query` best, best first. It can be a question,
        a few words or a whole message. A search by meaning always finds
        something, however little it has to do with the query."""

    @abstractmethod
    def recent(self, limit: int = 50) -> list[Memory]:
        """The memories added last, newest first."""

    @abstractmethod
    def delete(self, id: int) -> bool:
        """Delete a memory. False if there was none."""

    async def aadd(self, text: str, *, source: str = "user") -> Memory:
        return await asyncio.to_thread(self.add, text, source=source)

    async def asearch(self, query: str, limit: int = 5) -> list[Memory]:
        return await asyncio.to_thread(self.search, query, limit)

    async def arecent(self, limit: int = 50) -> list[Memory]:
        return await asyncio.to_thread(self.recent, limit)

    async def adelete(self, id: int) -> bool:
        return await asyncio.to_thread(self.delete, id)
