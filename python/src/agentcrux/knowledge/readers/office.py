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


_OUTLINE_LEVELS = tuple("012345678")  # 9 means text
_MAX_BOLD_HEADING = 120


def _row(cells: list[Element], text: Callable[[Element], str]) -> str:
    return " | ".join(" ".join(text(cell).split()) for cell in cells)


def read_docx(data: bytes) -> list[Section]:
    package = Package(data)
    levels = _heading_styles(package)
    # Each is a text, its heading level if it has one, and whether it is a bold line.
    found: list[tuple[str, int | None, bool]] = []

    def add(parent: Element) -> None:
        for element in parent:
            kind = tag(element)
            if kind == "p":
                if text := _run_text(element):
                    found.append((text, _heading_level(element, levels), _is_bold(element)))
            elif kind == "tbl":
                for row in _walk(element):
                    if tag(row) == "tr":
                        cells = [cell for cell in _walk(row) if tag(cell) == "tc"]
                        found.append((_row(cells, _cell_text), None, False))
            elif kind not in _HIDDEN:
                add(element)  # such as a content control around paragraphs

    add(package.xml("word/document.xml"))
    if not any(level for _, level, _ in found):  # nothing, or only a title
        found = _bold_headings(found)
    for name in ("word/footnotes.xml", "word/endnotes.xml"):
        if name in package.names:
            add(package.xml(name))
    outline = Outline()
    for text, level, _ in found:
        if level is None:
            outline.text(text)
        else:
            outline.heading(level, text)
    return outline.sections()


def _heading_styles(package: Package) -> dict[str | None, int]:
    """The levels of the styles that are for headings."""
    if "word/styles.xml" not in package.names:
        return {}
    levels: dict[str | None, int] = {}
    based_on = {}
    for style in package.xml("word/styles.xml"):
        id = attribute(style, "styleId")
        for child in _walk(style):
            value = attribute(child, "val") or ""
            if tag(child) == "name":  # an id can be in any language, but this can't
                if value.lower() == "title":
                    levels[id] = 0
                elif match := re.fullmatch(r"heading (\d)", value.lower()):
                    levels[id] = int(match[1])
            elif tag(child) == "outlineLvl" and value in _OUTLINE_LEVELS:
                levels.setdefault(id, int(value) + 1)
            elif tag(child) == "basedOn":
                based_on[id] = value
    for id in based_on:
        base, seen = id, set()
        while base in based_on and base not in levels and base not in seen:
            seen.add(base)
            base = based_on[base]
        if base in levels:
            levels.setdefault(id, levels[base])
    return levels


def _heading_level(paragraph: Element, levels: dict[str | None, int]) -> int | None:
    for element in _walk(paragraph):
        if tag(element) == "outlineLvl" and attribute(element, "val") in _OUTLINE_LEVELS:
            return int(attribute(element, "val") or 0) + 1
    style = next((e for e in _walk(paragraph) if tag(e) == "pStyle"), None)
    return levels.get(attribute(style, "val")) if style is not None else None


def _is_bold(paragraph: Element) -> bool:
    runs = [e for e in _walk(paragraph) if tag(e) == "r" and _run_text(e)]
    return bool(runs) and all(
        any(
            tag(mark) == "b" and attribute(mark, "val") not in ("0", "false", "off")
            for properties in run
            if tag(properties) == "rPr"
            for mark in properties
        )
        for run in runs
    )


def _bold_headings(
    found: list[tuple[str, int | None, bool]],
) -> list[tuple[str, int | None, bool]]:
    """Many documents have no real headings, only short lines in bold."""
    levels = [
        _numbered_level(text)
        if bold and len(text) <= _MAX_BOLD_HEADING and text[-1] not in ".,;:"
        else None
        for text, _, bold in found
    ]
    if sum(level is not None for level in levels) > len(found) / 2:
        return found  # bold means something else here
    result = []
    for (text, title, bold), level, following in zip(found, levels, [*levels[1:], 0], strict=True):
        if level is not None and following is not None and following <= level:
            level = None  # nothing is under it, so it's text
        result.append((text, title if title is not None else level, bold))
    return result


def _numbered_level(heading: str) -> int:
    """2 for "3.1 Method", and 1 without such a number."""
    number = re.match(r"(\d+(?:\.\d+)*)\.?\s", heading)
    return number[1].count(".") + 1 if number else 1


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
