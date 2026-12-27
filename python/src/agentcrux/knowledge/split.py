"""Cuts documents into passages that are short enough to search and to send to a model."""

from collections.abc import Iterator

from .readers import Section

# A few paragraphs: enough to answer a question, and to say what it's about.
MAX_CHARS = 1_500
# Repeated from the passage before, so nothing is lost where a text is cut.
_OVERLAP = 200


def split(section: Section) -> Iterator[tuple[str, str]]:
    """The passages of a section, and where each one is."""
    lines = [piece for line in enumerate(section.text.split("\n")) for piece in _short(*line)]
    start = 0
    while start < len(lines):
        header = section.header[:MAX_CHARS] if start and section.header else ""
        end = _end(lines, start, MAX_CHARS - len(header) // 2)
        text = "\n".join(line for _, line in lines[start:end]).strip("\n")
        if text.strip():
            place = section.place
            if section.first_line is not None:
                first, last = (section.first_line + lines[i][0] for i in (start, end - 1))
                numbers = f"{section.lines} {first}-{last}"
                if first == last:
                    numbers = f"{section.lines.removesuffix('s')} {first}"
                place = f"{place}, {numbers}" if place else numbers
            yield f"{header}\n{text}" if header else text, place
        if end == len(lines):
            return
        start = _next_start(lines, start, end)


def _short(number: int, line: str) -> Iterator[tuple[int, str]]:
    """A line in pieces that fit, cut between words where possible."""
    while len(line) > MAX_CHARS:
        cut = line.rfind(". ", MAX_CHARS // 2, MAX_CHARS) + 1
        cut = cut or line.rfind(" ", MAX_CHARS // 2, MAX_CHARS) + 1 or MAX_CHARS
        yield number, line[:cut]
        line = line[cut:]
    yield number, line


def _end(lines: list[tuple[int, str]], start: int, max_chars: int) -> int:
    size = 0
    paragraph = 0
    for index in range(start, len(lines)):
        size += len(lines[index][1]) + 1
        if size > max_chars and index > start:
            return paragraph or index
        if not lines[index][1].strip() and size > max_chars // 2:
            paragraph = index + 1
    return len(lines)


def _next_start(lines: list[tuple[int, str]], start: int, end: int) -> int:
    size = 0
    for index in range(end - 1, start, -1):
        size += len(lines[index][1]) + 1
        if size > _OVERLAP:
            return index + 1
    return end
