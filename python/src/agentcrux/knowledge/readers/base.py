"""What every reader returns, and helpers they share."""

import io
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from xml.etree import ElementTree

from ...errors import DocumentError
from ...llm import Image

# A small zip file can unpack to something enormous.
_MAX_UNPACKED_BYTES = 500_000_000

Transcribe = Callable[[Image], str]
"""Asks a model for the text in an image."""


@dataclass(frozen=True)
class Section:
    """A part of a document, such as a page, a slide or the text under a heading."""

    text: str
    place: str = ""
    """Where it is, e.g. "page 3"."""
    first_line: int | None = None
    """Set this to add line numbers to the place."""
    lines: str = "lines"
    """What to call the lines, e.g. "rows"."""
    header: str = ""
    """Repeated if the section is split, like the first row of a table."""


Reader = Callable[[bytes], list[Section]]
"""Turns a file's contents into sections."""


class Outline:
    """Collects text under the headings it belongs to."""

    def __init__(self) -> None:
        self._sections: list[Section] = []
        self._path: list[tuple[int, str]] = []
        self._lines: list[str] = []

    def heading(self, level: int, text: str) -> None:
        text = " ".join(text.split())
        if not text:
            return
        self._finish()
        self._path = [(above, title) for above, title in self._path if above < level]
        self._path.append((level, text))

    def text(self, text: str) -> None:
        self._lines.append(text)

    def sections(self) -> list[Section]:
        self._finish()
        return self._sections

    def _finish(self) -> None:
        text = "\n".join(self._lines).strip("\n")
        self._lines = []
        if text.strip():
            self._sections.append(Section(text, " > ".join(title for _, title in self._path)))


class Package:
    """A zip file with XML inside, which is what most office documents are."""

    def __init__(self, data: bytes) -> None:
        self._zip = zipfile.ZipFile(io.BytesIO(data))
        if sum(item.file_size for item in self._zip.infolist()) > _MAX_UNPACKED_BYTES:
            raise DocumentError("it is too large when unpacked")
        self.names = set(self._zip.namelist())

    def read(self, name: str) -> bytes:
        return self._zip.read(name)

    def xml(self, name: str) -> ElementTree.Element:
        return ElementTree.fromstring(self.read(name))


def tag(element: ElementTree.Element) -> str:
    """An element's name, without its namespace."""
    return element.tag.rpartition("}")[2] if isinstance(element.tag, str) else ""


def attribute(element: ElementTree.Element, name: str) -> str | None:
    """An attribute, whatever its namespace."""
    for key, value in element.attrib.items():
        if key.rpartition("}")[2] == name:
            return value
    return None
