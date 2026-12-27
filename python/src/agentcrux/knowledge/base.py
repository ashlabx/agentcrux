"""The knowledge interface: search your own documents."""

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    """A piece of a document."""

    text: str
    source: str
    """The document, e.g. "docs/refunds.md"."""
    place: str = ""
    """Where in the document, e.g. "page 3" or "lines 10-42"."""


@dataclass
class Added:
    """What add_file() or add_folder() did. Each document is in one of the lists."""

    added: list[str] = field(default_factory=list)
    """New or changed documents."""
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    """Documents that are no longer in the folder."""
    skipped: dict[str, str] = field(default_factory=dict)
    """Documents that can't be read, and why."""
    incomplete: dict[str, str] = field(default_factory=dict)
    """Documents, also listed as added or unchanged, that were only read in part."""


class KnowledgeProvider(ABC):
    """Holds documents, cut into passages that can be searched.

    knowledge.add_folder("docs")
    knowledge.search("How long do refunds take?")
    """

    @abstractmethod
    def add_file(self, path: str | Path) -> Added:
        """Add a document, or update it if it has changed. Raises DocumentError if
        it can't be read. If it was added before, that version is kept."""

    @abstractmethod
    def add_folder(self, path: str | Path) -> Added:
        """Add every document in a folder and the folders in it. Do it again to
        update: only files that have changed are read, and files that are gone are
        removed. A file that can't be read is skipped.

        Hidden files, links, folders of installed packages, and files that usually
        hold keys are left out.
        """

    @abstractmethod
    def add_text(self, text: str, *, source: str) -> Added:
        """Add a text that isn't in a file, such as a web page or database entry.
        `source` is its name. A text added under the same name before is replaced."""

    @abstractmethod
    def search(self, query: str, limit: int = 5) -> list[Passage]:
        """The passages that fit `query` best, best first. With an embedding model,
        this always finds something, however little it has to do with the query."""

    @abstractmethod
    def sources(self) -> list[str]:
        """The names of all documents."""

    @abstractmethod
    def remove(self, source: str) -> bool:
        """Remove a document, by the name that sources() gives. The file itself isn't
        touched. False if there was none."""

    async def aadd_file(self, path: str | Path) -> Added:
        return await asyncio.to_thread(self.add_file, path)

    async def aadd_folder(self, path: str | Path) -> Added:
        return await asyncio.to_thread(self.add_folder, path)

    async def aadd_text(self, text: str, *, source: str) -> Added:
        return await asyncio.to_thread(self.add_text, text, source=source)

    async def asearch(self, query: str, limit: int = 5) -> list[Passage]:
        return await asyncio.to_thread(self.search, query, limit)

    async def asources(self) -> list[str]:
        return await asyncio.to_thread(self.sources)

    async def aremove(self, source: str) -> bool:
        return await asyncio.to_thread(self.remove, source)
