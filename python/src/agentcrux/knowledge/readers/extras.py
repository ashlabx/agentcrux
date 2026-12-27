"""PDF, Excel and RTF files. These need the `documents` extra."""

import io
import struct
import threading
import zlib
from datetime import date, datetime

from ...llm import Image
from .base import Section, Transcribe
from .text import decode, table

# PDFium can't be used by two threads at once.
_PDFIUM = threading.Lock()
# About as much detail as vision models use.
_LONGEST_SIDE = 1_600


def read_pdf(data: bytes, transcribe: Transcribe | None = None) -> tuple[list[Section], int]:
    """The pages, and how many had no text and couldn't be read, such as scans."""
    import pypdfium2

    sections: list[Section] = []
    unread = 0
    with _PDFIUM:
        document = pypdfium2.PdfDocument(data)
        count = len(document)
    try:
        for index in range(count):
            scan = None
            with _PDFIUM:
                page = document[index]
                text = page.get_textpage().get_text_bounded().replace("\r\n", "\n").strip()
                if not text and transcribe is not None and not _is_empty(page):
                    scan = _picture(page)
                elif not text and not _is_empty(page):
                    unread += 1
            if scan is not None:
                text = transcribe(scan)
            if text:
                sections.append(Section(text, f"page {index + 1}"))
    finally:
        with _PDFIUM:
            document.close()
    return sections, unread


def _is_empty(page) -> bool:
    return next(page.get_objects(), None) is None


def _picture(page) -> Image:
    scale = _LONGEST_SIDE / max(page.get_size())
    bitmap = page.render(scale=scale, rev_byteorder=True, prefer_bgrx=False)
    # A PNG file is a few chunks, each with its length and a checksum.
    colors = {1: 0, 3: 2, 4: 6}[bitmap.n_channels]
    pixels = bytes(bitmap.buffer)
    width = bitmap.width * bitmap.n_channels
    rows = b"".join(
        b"\0" + pixels[start : start + width]
        for start in range(0, bitmap.stride * bitmap.height, bitmap.stride)
    )
    size = struct.pack(">IIBBBBB", bitmap.width, bitmap.height, 8, colors, 0, 0, 0)
    chunks = ((b"IHDR", size), (b"IDAT", zlib.compress(rows)), (b"IEND", b""))
    png = b"\x89PNG\r\n\x1a\n" + b"".join(
        struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        for kind, body in chunks
    )
    return Image(data=png, media_type="image/png")


def read_excel(data: bytes) -> list[Section]:
    import openpyxl

    book = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        sections = []
        for sheet in book.worksheets:
            rows = [[_cell(value) for value in row] for row in sheet.iter_rows(values_only=True)]
            sections += table(rows, f"sheet {sheet.title}")
        return sections
    finally:
        book.close()


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime) and value.time() == datetime.min.time():
        value = value.date()
    return value.isoformat() if isinstance(value, date) else str(value)


def read_rtf(data: bytes) -> list[Section]:
    from striprtf.striprtf import rtf_to_text

    return [Section(rtf_to_text(decode(data), errors="ignore"), first_line=1)]
