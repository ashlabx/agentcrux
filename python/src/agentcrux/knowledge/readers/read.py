"""Picks the reader for a file."""

from collections.abc import Mapping
from pathlib import PurePath
from typing import NamedTuple

from ...errors import AgentCruxError, DocumentError, MissingDependencyError
from ...llm import Image
from . import extras, office, text
from .base import Reader, Section, Transcribe

_READERS: dict[str, Reader] = {
    ".csv": text.read_csv,
    ".docm": office.read_docx,
    ".docx": office.read_docx,
    ".eml": text.read_email,
    ".epub": office.read_epub,
    ".htm": text.read_html,
    ".html": text.read_html,
    ".ipynb": text.read_notebook,
    ".markdown": text.read_markdown,
    ".md": text.read_markdown,
    ".odp": office.read_open_document,
    ".ods": office.read_open_document,
    ".odt": office.read_open_document,
    ".pptm": office.read_pptx,
    ".pptx": office.read_pptx,
    ".rtf": extras.read_rtf,
    ".tsv": text.read_csv,
    ".xhtml": text.read_html,
    ".xlsm": extras.read_excel,
    ".xlsx": extras.read_excel,
}
_IMAGES = {
    ".gif": "image/gif",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
_OLD = {
    ".doc": ".docx",
    ".ppt": ".pptx",
    ".xls": ".xlsx",
    ".msg": ".eml",
    ".pages": ".docx or .pdf",
    ".numbers": ".xlsx",
    ".key": ".pptx or .pdf",
}


class Contents(NamedTuple):
    sections: list[Section]
    unread_pages: int = 0
    """Scanned pages that need a model to read them."""


def read_document(
    name: str,
    data: bytes,
    *,
    readers: Mapping[str, Reader] | None = None,
    transcribe: Transcribe | None = None,
) -> Contents:
    """The text in a file. Its name says what kind it is; if that's an unknown
    kind, it's read as plain text. Raises DocumentError if it can't be read."""
    kind = PurePath(name).suffix.lower()
    try:
        if readers and kind in readers:
            return Contents(readers[kind](data))
        if kind == ".pdf":
            return Contents(*extras.read_pdf(data, transcribe))
        if kind in _IMAGES:
            if transcribe is None:
                raise DocumentError("reading images needs a model: pass `llm`")
            found = transcribe(Image(data=data, media_type=_IMAGES[kind]))
            return Contents([Section(found)] if found else [])
        if kind in _OLD and b"\0" in data[:1000]:
            raise DocumentError(f"{kind} files can't be read; save it as {_OLD[kind]}")
        return Contents(_READERS.get(kind, text.read_text)(data))
    except ImportError as exc:
        raise MissingDependencyError(
            f"reading {kind} files needs the 'documents' extra: "
            'pip install "agentcrux[documents]"'
        ) from exc
    except AgentCruxError:
        raise
    except Exception as exc:  # a damaged file can break a reader in any way
        raise DocumentError(f"it can't be read: {type(exc).__name__}: {exc}") from exc
