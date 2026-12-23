"""The text of the pages a document's sections use."""

import re
from pathlib import Path

import pypdfium2 as pdfium
from bs4 import BeautifulSoup, Tag

from corpus.clean import clean, drop_references, drop_running_lines
from corpus.sources import Document

PAGE_MARK = re.compile(r"<!--\s*page (\d+)\s*-->")
BLOCKS = ("h2", "h3", "h4", "p", "li", "tr", "ul", "ol", "table", "div", "section", "br")
SECTIONS = "main .block-field-blocknodehealth-topicsfield-component-sections"
# NHLBI page furniture, glossary pop-ups and media.
NOT_CONTENT = (
    "script, style, nav, figure, figcaption, button, form, iframe, noscript, h1, img, "
    ".usa-modal, .block-addtoany, .block-language, .field--name-field-last-updated, .component-callout-container"
)


def pages(doc: Document, root: Path) -> list[tuple[int | None, str]]:
    """(page number, cleaned text); HTML has no page numbers."""
    path = root / doc.file
    if path.suffix == ".html":
        return [(None, clean(_html(path.read_text(encoding="utf-8")), doc.replace, join=False))]
    if path.suffix == ".md":
        parts = PAGE_MARK.split(path.read_text(encoding="utf-8"))
        if len(parts) == 1:  # copied from a web page: no page numbers
            return [(None, clean(parts[0], doc.replace, join=False))]
        numbered = zip(map(int, parts[1::2]), parts[2::2])
        return _wanted(doc, list(numbered), join=False)
    pdf = pdfium.PdfDocument(path)
    try:
        # Only what is on the page: some PDFs keep a second, hidden copy of their text outside it.
        raw = [page.get_textpage().get_text_bounded() for page in pdf]
    finally:
        pdf.close()
    return _wanted(doc, list(enumerate(drop_references(drop_running_lines(raw)), 1)), join=True)


def _wanted(doc: Document, numbered: list[tuple[int, str]], join: bool) -> list[tuple[int | None, str]]:
    spans = [section.pages or (1, float("inf")) for section in doc.sections]
    result = []
    for number, text in numbered:
        if any(first <= number <= last for first, last in spans):
            text = clean(text, doc.replace, join)
            if text:
                result.append((number, text))
    return result


def _html(markup: str) -> str:
    soup = BeautifulSoup(markup, "html.parser")
    # MedlinePlus: only the topic summary. NHLBI: the article, not the side menu.
    content = soup.find(id="topic-summary") or soup.select_one(SECTIONS) or soup.find("main")
    for node in content.select(NOT_CONTENT):
        node.decompose()
    # Source line breaks are only spaces; lines come from the block elements.
    for text in list(content.find_all(string=True)):
        text.replace_with(re.sub(r"\s+", " ", text))
    for node in content.find_all(BLOCKS):
        _break(node)
    lines = (" ".join(line.split()) for line in content.get_text().splitlines())
    return "\n".join(line for line in lines if line and line not in ("-", "##"))


def _break(node: Tag) -> None:
    node.insert_before("\n")
    if node.name == "li":
        node.insert(0, "- ")
    elif node.name in ("h2", "h3", "h4"):
        node.insert(0, "## ")
    node.insert_after("\n")
