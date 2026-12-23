"""documents.yaml: which files may be loaded, and which pages of them."""

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import yaml


class SourceError(Exception):
    pass


@dataclass
class Span:
    page: int
    start: str
    end: str


@dataclass
class Section:
    topic: str
    label: str
    pages: tuple[int, int] | None
    only: str | None
    keep_together: list[Span]
    skip: list[Span] = field(default_factory=list)  # text left out: drug doses


@dataclass
class Document:
    id: str
    title: str
    url: str
    licence: str
    issued: str | None
    file: str
    sha256: str
    rights: str
    rights_basis: str
    replace: dict[str, str]
    sections: list[Section]


def load(path: Path, root: Path, topics: set[str]) -> list[Document]:
    """Reads documents.yaml; `root` holds the source files, `topics` the known topic ids."""
    documents: list[Document] = []
    for entry in yaml.safe_load(path.read_text(encoding="utf-8"))["documents"]:
        document = Document(
            id=entry["id"],
            title=entry["title"],
            url=entry["url"],
            licence=entry["licence"],
            issued=str(entry["issued"]) if entry.get("issued") else None,
            file=entry["file"],
            sha256=entry["sha256"],
            rights=entry["rights"],
            rights_basis=entry["rights_basis"],
            replace=entry.get("replace") or {},
            sections=[_section(section) for section in entry["sections"]],
        )
        # Transcripts are typed by us and live with documents.yaml, not with the downloads.
        if document.file.endswith(".md"):
            document.file = str((path.parent / document.file).resolve())
        _check(document, root, topics)
        if any(document.id == other.id for other in documents):
            raise SourceError(f"{document.id}: listed twice")
        documents.append(document)
    return documents


def _section(entry: dict) -> Section:
    return Section(
        topic=entry["topic"],
        label=entry["label"],
        pages=tuple(entry["pages"]) if entry.get("pages") else None,
        only=entry.get("only"),
        keep_together=[Span(**span) for span in entry.get("keep_together") or []],
        skip=[Span(**span) for span in entry.get("skip") or []],
    )


def _check(document: Document, root: Path, topics: set[str]) -> None:
    def refuse(reason: str):
        raise SourceError(f"{document.id}: {reason}")

    if document.rights != "confirmed":
        refuse(f"rights are {document.rights!r}, only confirmed documents are loaded")
    url = urlsplit(document.url)
    if (url.hostname or "").endswith("medlineplus.gov") and url.path.startswith("/ency/"):
        refuse("medlineplus.gov/ency/ is copyrighted and never loaded")
    if hashlib.sha256((root / document.file).read_bytes()).hexdigest() != document.sha256:
        refuse(f"sha256 of {document.file} differs, the file changed")
    spans: list[tuple[float, float]] = []
    for section in document.sections:
        if section.topic not in topics:
            refuse(f"unknown topic {section.topic!r}")
        # A section without pages covers the whole file.
        first, last = section.pages or (0, float("inf"))
        if any(first <= other_last and other_first <= last for other_first, other_last in spans):
            refuse(f"page ranges overlap at {section.label!r}")
        spans.append((first, last))
