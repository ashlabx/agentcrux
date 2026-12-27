"""Plain text, code, Markdown, web pages, tables, notebooks and emails."""

import codecs
import csv
import email
import email.policy
import io
import json
import re
from html.parser import HTMLParser

from ...errors import DocumentError
from .base import Outline, Section

_BOMS = {
    codecs.BOM_UTF8: "utf-8-sig",
    codecs.BOM_UTF16_LE: "utf-16",
    codecs.BOM_UTF16_BE: "utf-16",
}


def decode(data: bytes) -> str:
    return _decode(data).replace("\r\n", "\n")


def _decode(data: bytes) -> str:
    for bom, encoding in _BOMS.items():
        if data.startswith(bom):
            return data.decode(encoding, errors="replace")
    if b"\0" in data[:100_000]:
        raise DocumentError("it isn't text, and no reader is known for it")
    try:
        return data.decode()
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")  # common in older Windows files


def read_text(data: bytes) -> list[Section]:
    return [Section(decode(data), first_line=1)]


def read_markdown(data: bytes) -> list[Section]:
    outline = Outline()
    fence = ""
    for line in decode(data).splitlines():
        marks = re.match(r" {0,3}(`{3,}|~{3,})", line)
        if marks and not fence:
            fence = marks[1]
        elif marks and marks[1].startswith(fence):
            fence = ""
        elif not fence and (heading := re.match(r" {0,3}(#{1,6})\s+(.*?)\s*#*$", line)):
            outline.heading(len(heading[1]), heading[2])
            continue
        outline.text(line)
    return outline.sections()


class _Page(HTMLParser):
    _SKIPPED = frozenset({"script", "style", "template", "noscript", "svg", "nav"})
    _BLOCKS = frozenset(
        "address article aside blockquote br dd div dl dt figcaption figure footer form header hr "
        "li main ol p pre section table tr ul".split()
    )

    def __init__(self) -> None:
        super().__init__()
        self.outline = Outline()
        self._line: list[str] = []
        self._skipping: list[str] = []
        self._preformatted = 0

    def handle_starttag(self, tag: str, attrs: object) -> None:
        if tag in self._SKIPPED:
            self._skipping.append(tag)
        elif tag in self._BLOCKS or re.fullmatch("h[1-6]|title", tag):
            self._end_line()
        elif tag in ("td", "th") and "".join(self._line).strip():
            self._line.append(" | ")
        self._preformatted += tag == "pre"

    def handle_endtag(self, tag: str) -> None:
        if self._skipping:
            if tag == self._skipping[-1]:
                self._skipping.pop()
        elif re.fullmatch("h[1-6]|title", tag):
            level = 0 if tag == "title" else int(tag[1])
            self.outline.heading(level, "".join(self._line))
            self._line = []
        elif tag in self._BLOCKS:
            self._end_line()
        if tag == "pre" and self._preformatted:
            self._preformatted -= 1

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self._line.append(data if self._preformatted else re.sub(r"\s+", " ", data))

    def _end_line(self) -> None:
        line = "".join(self._line)
        self._line = []
        if line.strip():
            self.outline.text(line.strip("\n") if self._preformatted else line.strip())

    def sections(self) -> list[Section]:
        self.close()
        self._end_line()
        return self.outline.sections()


def html_sections(text: str) -> list[Section]:
    page = _Page()
    page.feed(text)
    return page.sections()


def read_html(data: bytes) -> list[Section]:
    declared = re.search(rb"<meta[^>]+charset=[\"']?([\w-]+)", data[:2000], re.IGNORECASE)
    if declared:
        try:
            return html_sections(data.decode(declared[1].decode(), errors="replace"))
        except LookupError:
            pass  # an encoding that doesn't exist
    return html_sections(decode(data))


def table(rows: list[list[str]], place: str = "") -> list[Section]:
    """A section for a table. Its first row is taken for the column names."""
    lines = [" | ".join(" ".join(cell.split()) for cell in row).rstrip(" |") for row in rows]
    if not any(lines):
        return []
    header = lines[0] if len(lines) > 1 else ""
    return [Section("\n".join(lines), place, first_line=1, lines="rows", header=header)]


def read_csv(data: bytes) -> list[Section]:
    text = decode(data)
    try:
        dialect = csv.Sniffer().sniff(text[:10_000], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    return table(list(csv.reader(io.StringIO(text, newline=""), dialect)))


def read_notebook(data: bytes) -> list[Section]:
    sections = []
    for number, cell in enumerate(json.loads(data)["cells"], 1):
        parts = ["".join(cell["source"])]
        for output in cell.get("outputs", []):
            shown = output.get("text") or output.get("data", {}).get("text/plain", "")
            parts.append("".join(shown))
        text = "\n".join(part for part in parts if part.strip())
        if text:
            sections.append(Section(text, f"cell {number}"))
    return sections


def read_email(data: bytes) -> list[Section]:
    message = email.message_from_bytes(data, policy=email.policy.default)
    names = ("Subject", "From", "To", "Cc", "Date")
    top = "\n".join(f"{name}: {message[name]}" for name in names if message[name])
    files = [part.get_filename() or "unnamed" for part in message.iter_attachments()]
    if files:
        top += f"\nAttachments (not read): {', '.join(files)}"
    body = message.get_body(("plain", "html"))
    if body is None:
        return [Section(top)]
    text = body.get_content()
    if body.get_content_subtype() == "html":
        text = "\n".join(section.text for section in html_sections(text))
    return [Section(f"{top}\n\n{text}")]
