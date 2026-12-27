"""Run your own code before and after every call to a knowledge provider."""

from pathlib import Path

from .._hooks import Hooked
from .base import Added, KnowledgeProvider, Passage


class HookedKnowledgeProvider(Hooked, KnowledgeProvider):
    """Wraps any provider. See Hooked for what `before` and `after` may do.

    These see the path of a file, not what is in it. To change or refuse the text
    of documents, use the `before_store` option of the provider itself.
    """

    def add_file(self, path: str | Path) -> Added:
        return self._run("add_file", path=path)

    def add_folder(self, path: str | Path) -> Added:
        return self._run("add_folder", path=path)

    def add_text(self, text: str, *, source: str) -> Added:
        return self._run("add_text", text=text, source=source)

    def search(self, query: str, limit: int = 5) -> list[Passage]:
        return self._run("search", query=query, limit=limit)

    def sources(self) -> list[str]:
        return self._run("sources")

    def remove(self, source: str) -> bool:
        return self._run("remove", source=source)

    async def aadd_file(self, path: str | Path) -> Added:
        return await self._arun("add_file", path=path)

    async def aadd_folder(self, path: str | Path) -> Added:
        return await self._arun("add_folder", path=path)

    async def aadd_text(self, text: str, *, source: str) -> Added:
        return await self._arun("add_text", text=text, source=source)

    async def asearch(self, query: str, limit: int = 5) -> list[Passage]:
        return await self._arun("search", query=query, limit=limit)

    async def asources(self) -> list[str]:
        return await self._arun("sources")

    async def aremove(self, source: str) -> bool:
        return await self._arun("remove", source=source)
