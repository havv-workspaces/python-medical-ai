"""Plain text from PDF and HTML, one heading, bullet or paragraph per line."""

import re
import unicodedata


class BadText(Exception):
    pass


# Bullets written with a symbol font.
SYMBOLS = str.maketrans({"\uf0b7": "•", "\uf0a7": "•", "\uf0fc": "•", "\uf02b": "+"})
# What pdfium writes for a hyphen at the end of a line.
MARK = re.compile("[\x02\ufffe](?:[ \t]*\r?\n)?")
VIETNAMESE = re.compile("[ăđơưĂĐƠƯ]")
BROKEN = "ƣƢÖ\ufffd"
BULLET = re.compile(r"^([-+•♦○*]\s|Bảng\s+\d)")
NUMBERED = re.compile(r"^(?:CHƯƠNG \d+\.?|[IVX]+\.|\d+(?:\.\d+)*\.)\s*(.)")
REFERENCES = re.compile(r"(?i)^\W*(\d+\.\s*)?(tài liệu tham khảo|references)\s*:?$")
EDGE_PAGES = 3  # a header or footer is on at least this many pages, and on half of them
MAX_HEADING = 110


def is_heading(line: str) -> bool:
    if line.startswith("## "):
        return True
    numbered = NUMBERED.match(line)
    return bool(numbered) and numbered.group(1).isupper() and len(line) <= MAX_HEADING


def is_title(line: str) -> bool:
    """A line written in capitals."""
    return line == line.upper() and sum(c.isalpha() for c in line) >= 10


def clean(text: str, replace: dict[str, str], join: bool = True) -> str:
    """`join` puts wrapped PDF lines back together; HTML and transcripts already have whole lines."""
    text = unicodedata.normalize("NFC", text)
    for old, new in replace.items():
        text = text.replace(old, new)
    text = MARK.sub("-" if VIETNAMESE.search(text) else "", text.translate(SYMBOLS))
    lines = _without_page_number([line for line in (" ".join(raw.split(" ")).strip() for raw in text.splitlines()) if line])
    if join:
        lines = _join(lines)
    result = "\n".join(lines)
    for character in result:
        if character in BROKEN or (character != "\n" and unicodedata.category(character) in ("Cc", "Co", "Cn", "Cs")):
            at = result.index(character)
            raise BadText(f"U+{ord(character):04X} in {result[max(0, at - 30):at + 30]!r}")
    return result


def _without_page_number(lines: list[str]) -> list[str]:
    if lines and lines[0].isdigit():
        lines = lines[1:]
    if lines and lines[-1].isdigit():
        lines = lines[:-1]
    return lines


def _join(lines: list[str]) -> list[str]:
    joined: list[str] = []
    for line in lines:
        if joined and _continues(joined[-1], line):
            joined[-1] = f"{joined[-1]} {line}"
        else:
            joined.append(line)
    return joined


def _continues(previous: str, line: str) -> bool:
    if BULLET.match(line) or is_heading(line):
        return False
    if is_title(previous) or is_title(line):
        return is_title(previous) and is_title(line)
    # A short numbered line is a heading; a long one is a wrapped list item.
    if is_heading(previous) and len(previous) < 60:
        return False
    return not previous.endswith((".", ":", ";", "?", "!"))


def drop_running_lines(pages: list[str]) -> list[str]:
    """Drops headers and footers: first or last lines on most pages, whatever their numbers."""
    split = [[line.strip() for line in page.splitlines() if line.strip()] for page in pages]
    split = [_without_page_number(lines) for lines in split]
    seen: dict[str, int] = {}
    for lines in split:
        for edge in {re.sub(r"\d+", "", line) for line in (lines[:1] + lines[-1:])}:
            seen[edge] = seen.get(edge, 0) + 1
    needed = max(EDGE_PAGES, len(split) // 2)
    for lines in split:
        for index in (-1, 0):
            if not lines or seen.get(re.sub(r"\d+", "", lines[index]), 0) < needed:
                continue
            if not (REFERENCES.match(lines[index]) or is_heading(lines[index]) or is_title(lines[index])):
                del lines[index]
    return ["\n".join(lines) for lines in split]


def drop_references(pages: list[str]) -> list[str]:
    """Drops each reference list, which may run over pages, up to the next title in capitals."""
    inside = False
    kept = []
    for page in pages:
        lines = []
        for line in (raw.strip() for raw in page.splitlines()):
            if REFERENCES.match(line):
                inside = True
            elif inside and is_title(line):
                inside = False
            if not inside:
                lines.append(line)
        kept.append("\n".join(lines))
    return kept
