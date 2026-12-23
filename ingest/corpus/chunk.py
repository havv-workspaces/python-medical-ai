"""Passages that follow the headings of a section."""

import re
from bisect import bisect_right
from dataclasses import dataclass

from corpus.clean import is_heading, is_title
from corpus.sources import Document, Section

MAX_CHARS = 1500  # about 490 tokens
MAX_KEPT = 3000  # a table that must not be cut
SHORT = 400
OVERLAP = 180


class ChunkError(Exception):
    pass


@dataclass
class Chunk:
    document_id: str
    topic: str
    heading: str | None
    page_start: int | None
    page_end: int | None
    text: str


@dataclass
class _Block:
    start: int
    end: int
    heading: str | None
    kept: bool = False
    own: int = 0  # length of the part that gave the heading

    def __post_init__(self):
        self.own = self.end - self.start


def chunks(doc: Document, section: Section, pages: list[tuple[int | None, str]]) -> list[Chunk]:
    text, starts, numbers = _flatten(section, pages)
    text, starts = _skip(doc, section, text, starts, numbers)

    def page_at(position: int) -> int | None:
        return numbers[bisect_right(starts, position) - 1]

    headings = _headings(text)
    result = []
    for block in _blocks(doc, section, text, starts, numbers, headings):
        names = [name for name in (_parent(headings, block), block.heading) if name]
        first_line = f"{section.label}: {' › '.join(names)}" if names else section.label
        for start, end in _pieces(text, block, first_line):
            body = text[start:end].strip()
            # The heading is already on the first line.
            lines = body.split("\n")
            if block.heading and lines[0].removeprefix("## ") == block.heading:
                body = "\n".join(lines[1:])
            if not body:
                continue
            passage = f"{first_line}\n{body}"
            if block.kept and len(passage) > MAX_KEPT:
                raise ChunkError(f"{doc.id} page {page_at(start)}: kept-together text is over {MAX_KEPT} characters")
            if not section.only or section.only.lower() in body.lower():
                result.append(Chunk(doc.id, section.topic, block.heading, page_at(start), page_at(end - 1), passage))
    return result


def _flatten(section: Section, pages):
    """The section's text as one string, with where each page starts."""
    first, last = section.pages or (None, None)
    parts, starts, numbers, length = [], [], [], 0
    for number, content in pages:
        if number is None or first is None or first <= number <= last:
            parts.append(content)
            starts.append(length)
            numbers.append(number)
            length += len(content) + 1
    return "\n".join(parts), starts, numbers


def _find(doc, span, text, starts, numbers) -> tuple[int, int]:
    """Where `span` is, searching from the top of its page; its end phrase is part of it."""
    page = starts[numbers.index(span.page)] if span.page in numbers else None
    start = text.find(span.start, page) if page is not None else -1
    end = text.find(span.end, start) if start >= 0 else -1
    if end < 0:
        raise ChunkError(f"{doc.id} page {span.page}: {span.start!r} … {span.end!r} not found")
    return start, end + len(span.end)


def _skip(doc, section, text, starts, numbers) -> tuple[str, list[int]]:
    """Cuts the skipped spans out and moves the page starts back with the text."""
    for span in section.skip:
        start, end = _find(doc, span, text, starts, numbers)
        # A cut of whole lines takes its line break too, so the next text keeps its own page.
        if (start == 0 or text[start - 1] == "\n") and text[end : end + 1] == "\n":
            end += 1
        text = text[:start] + text[end:]
        starts = [at - max(0, min(at, end) - start) for at in starts]
    return text, starts


def _headings(text: str) -> dict[int, str]:
    """Every heading by its position, in order."""
    lines = re.finditer(r"[^\n]+", text)
    return {line.start(): line[0].removeprefix("## ") for line in lines if is_heading(line[0]) or is_title(line[0])}


def _number(heading: str | None) -> list[str]:
    """["2", "5", "2"] of "2.5.2. Chỉ định"; empty without a number."""
    match = re.match(r"\d+(?:\.\d+)*(?=\.)", heading or "")
    return match[0].split(".") if match else []


def _parent(headings: dict[int, str], block: "_Block") -> str | None:
    """The nearest heading above: the last one whose number is the longest beginning of the block's own."""
    own, parent, depth = _number(block.heading), None, 0
    for position, heading in headings.items():
        number = _number(heading)
        if position < block.end and depth <= len(number) < len(own) and number and own[: len(number)] == number:
            parent, depth = heading, len(number)
    return parent


def _blocks(doc, section, text, starts, numbers, headings) -> list[_Block]:
    kept = [_find(doc, span, text, starts, numbers) for span in section.keep_together]

    cuts = sorted({0, len(text), *headings, *(edge for span in kept for edge in span)})
    blocks, heading = [], None
    for start, end in zip(cuts, cuts[1:]):
        inside = next((span for span in kept if span[0] <= start < span[1]), None)
        heading = headings.get(start, heading)
        if inside and start != inside[0]:
            blocks[-1].end = end  # a heading inside a table does not cut it
        else:
            blocks.append(_Block(start, end, heading, kept=bool(inside)))
    return _join_short(blocks)


def _join_short(blocks: list[_Block]) -> list[_Block]:
    joined: list[_Block] = []
    for block in blocks:
        previous = joined[-1] if joined else None
        if previous and not previous.kept and not block.kept and previous.end - previous.start < SHORT:
            _absorb(previous, block)
        else:
            joined.append(block)
    if len(joined) > 1:
        previous, last = joined[-2], joined[-1]
        if not previous.kept and not last.kept and last.end - last.start < SHORT:
            _absorb(previous, last)
            joined.pop()
    return joined


def _absorb(block: _Block, following: _Block) -> None:
    """The longer part names the joined block."""
    block.end = following.end
    if following.own > block.own:
        block.heading, block.own = following.heading, following.own


def _pieces(text: str, block: _Block, first_line: str) -> list[tuple[int, int]]:
    if block.kept:
        return [(block.start, block.end)]
    room = MAX_CHARS - len(first_line) - 1
    pieces, start = [], block.start
    while block.end - start > room:
        limit = start + room
        cut = text.rfind("\n", start + room // 2, limit)
        if cut < 0:
            cut = text.rfind(" ", start + room // 2, limit)
        if cut < 0:
            cut = limit
        pieces.append((start, cut))
        # Start again OVERLAP characters back, at the beginning of a word.
        back = re.compile(r"(?<!\S)\S").search(text, cut - OVERLAP, cut)
        start = back.start() if back else cut
    pieces.append((start, block.end))
    return pieces
