"""Run your own code before and after every call to a memory provider."""

from .._hooks import Hooked
from .base import Memory, MemoryProvider


class HookedMemoryProvider(Hooked, MemoryProvider):
    """Wraps any provider. See Hooked for what `before` and `after` may do."""

    @property
    def by_meaning(self) -> bool:
        return self._provider.by_meaning

    def add(self, text: str, *, source: str = "user") -> Memory:
        return self._run("add", text=text, source=source)

    def search(self, query: str, limit: int = 5) -> list[Memory]:
        return self._run("search", query=query, limit=limit)

    def recent(self, limit: int = 50) -> list[Memory]:
        return self._run("recent", limit=limit)

    def delete(self, id: int) -> bool:
        return self._run("delete", id=id)

    async def aadd(self, text: str, *, source: str = "user") -> Memory:
        return await self._arun("add", text=text, source=source)

    async def asearch(self, query: str, limit: int = 5) -> list[Memory]:
        return await self._arun("search", query=query, limit=limit)

    async def arecent(self, limit: int = 50) -> list[Memory]:
        return await self._arun("recent", limit=limit)

    async def adelete(self, id: int) -> bool:
        return await self._arun("delete", id=id)
