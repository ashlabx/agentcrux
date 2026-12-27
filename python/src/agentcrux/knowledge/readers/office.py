"""Word, PowerPoint, OpenDocument and EPUB files. All of them are XML in a zip file."""

import posixpath
import re
from collections.abc import Callable, Iterator
from urllib.parse import unquote
from xml.etree.ElementTree import Element

from .base import Outline, Package, Section, attribute, tag
from .text import read_html, table

# Deleted or moved text, and copies of text for older programs.
_HIDDEN = frozenset({"del", "moveFrom", "Fallback"})


def _walk(element: Element) -> Iterator[Element]:
    """Every element inside, except hidden ones."""
    for child in element:
        if tag(child) not in _HIDDEN:
            yield child
            yield from _walk(child)


def _run_text(paragraph: Element) -> str:
    """The text of a Word or PowerPoint paragraph."""
    parts = []
    for element in _walk(paragraph):
        match tag(element):
            case "t":
                parts.append(element.text or "")
            case "tab":
                parts.append("\t")
            case "br" | "cr":
                parts.append("\n")
    return "".join(parts).strip()


def _cell_text(cell: Element) -> str:
    return " ".join(_run_text(p) for p in _walk(cell) if tag(p) == "p")


def _row(cells: list[Element], text: Callable[[Element], str]) -> str:
    return " | ".join(" ".join(text(cell).split()) for cell in cells)


def read_docx(data: bytes) -> list[Section]:
    package = Package(data)
    levels = {}  # style ids can be in any language, but the names of headings can't
    if "word/styles.xml" in package.names:
        for style in package.xml("word/styles.xml"):
            for child in style:
                if tag(child) == "name":
                    name = (attribute(child, "val") or "").lower()
                    if name == "title":
                        levels[attribute(style, "styleId")] = 0
                    elif found := re.fullmatch(r"heading (\d)", name):
                        levels[attribute(style, "styleId")] = int(found[1])
    outline = Outline()

    def add(parent: Element) -> None:
        for element in parent:
            kind = tag(element)
            if kind == "p":
                style = next((e for e in _walk(element) if tag(e) == "pStyle"), None)
                level = levels.get(attribute(style, "val")) if style is not None else None
                text = _run_text(element)
                if level is not None and text:
                    outline.heading(level, text)
                elif text:
                    outline.text(text)
            elif kind == "tbl":
                for row in _walk(element):
                    if tag(row) == "tr":
                        cells = [cell for cell in _walk(row) if tag(cell) == "tc"]
                        outline.text(_row(cells, _cell_text))
            elif kind not in _HIDDEN:
                add(element)  # such as a content control around paragraphs

    add(package.xml("word/document.xml"))
    for name in ("word/footnotes.xml", "word/endnotes.xml"):
        if name in package.names:
            add(package.xml(name))
    return outline.sections()


def _links(package: Package, name: str) -> dict[str, tuple[str, str]]:
    """What a part of an Office file refers to: id -> (type, part)."""
    folder, file = posixpath.split(name)
    links = f"{folder}/_rels/{file}.rels"
    if links not in package.names:
        return {}
    found = {}
    for link in package.xml(links):
        target = posixpath.normpath(posixpath.join(folder, link.get("Target", ""))).lstrip("/")
        found[link.get("Id", "")] = (link.get("Type", "").rpartition("/")[2], target)
    return found


def read_pptx(data: bytes) -> list[Section]:
    package = Package(data)
    main = "ppt/presentation.xml"
    links = _links(package, main)
    slides = [e for e in package.xml(main).iter() if tag(e) == "sldId"]
    sections = []
    for number, slide in enumerate(slides, 1):
        relation = next(v for k, v in slide.attrib.items() if k.endswith("}id"))
        name = links[relation][1]
        parts = _slide_text(package.xml(name))
        for kind, target in _links(package, name).values():
            if kind == "notesSlide" and (notes := _slide_text(package.xml(target))):
                parts += ["Notes:", *notes]
        if parts:
            sections.append(Section("\n".join(parts), f"slide {number}"))
    return sections


def _slide_text(slide: Element) -> list[str]:
    lines = []
    in_tables = set()
    for element in _walk(slide):
        if tag(element) == "tr":
            cells = [cell for cell in element if tag(cell) == "tc"]
            lines.append(_row(cells, _cell_text))
            in_tables.update(element.iter())
        elif tag(element) == "p" and element not in in_tables and (text := _run_text(element)):
            lines.append(text)
    return lines


def _open_text(element: Element) -> str:
    """The text of an OpenDocument paragraph, where spaces and tabs are elements."""
    parts = [element.text or ""]
    for child in element:
        kind = tag(child)
        if kind == "s":
            parts.append(" " * int(attribute(child, "c") or 1))
        elif kind in ("tab", "line-break"):
            parts.append("\t" if kind == "tab" else "\n")
        elif kind != "annotation":
            parts.append(_open_text(child))
        parts.append(child.tail or "")
    return "".join(parts)


def read_open_document(data: bytes) -> list[Section]:
    """Text documents, presentations and spreadsheets."""
    body = next(e for e in Package(data).xml("content.xml") if tag(e) == "body")
    outline = Outline()
    sections: list[Section] = []

    def cell_text(cell: Element) -> str:
        return " ".join(_open_text(p) for p in cell.iter() if tag(p) in ("p", "h"))

    def cells(row: Element) -> list[Element]:
        return [cell for cell in row if tag(cell) == "table-cell"]

    def add(parent: Element) -> None:
        for element in parent:
            kind = tag(element)
            if kind == "h":
                outline.heading(int(attribute(element, "outline-level") or 1), _open_text(element))
            elif kind == "p":
                outline.text(_open_text(element))
            elif kind == "table-row":
                outline.text(_row(cells(element), cell_text))
            elif kind not in ("tracked-changes", "annotation"):
                add(element)

    for content in body:
        if tag(content) == "spreadsheet":
            for sheet in (e for e in content if tag(e) == "table"):
                rows = [[cell_text(c) for c in cells(r)] for r in sheet.iter() if _is_row(r)]
                sections += table(rows, f"sheet {attribute(sheet, 'name')}")
        elif tag(content) == "presentation":
            pages = [e for e in content if tag(e) == "page"]
            for number, page in enumerate(pages, 1):
                outline = Outline()
                add(page)
                text = "\n".join(section.text for section in outline.sections())
                if text:
                    sections.append(Section(text, f"slide {number}"))
        else:
            add(content)
            sections += outline.sections()
    return sections


def _is_row(element: Element) -> bool:
    return tag(element) == "table-row"


def read_epub(data: bytes) -> list[Section]:
    package = Package(data)
    container = package.xml("META-INF/container.xml")
    main = next(e for e in container.iter() if tag(e) == "rootfile").attrib["full-path"]
    book = package.xml(main)
    files = {e.get("id"): e.get("href", "") for e in book.iter() if tag(e) == "item"}
    sections = []
    for item in (e for e in book.iter() if tag(e) == "itemref"):
        name = posixpath.join(posixpath.dirname(main), unquote(files[item.get("idref")]))
        sections += read_html(package.read(posixpath.normpath(name)))
    return sections
