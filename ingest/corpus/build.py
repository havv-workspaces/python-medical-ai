"""The corpus of all documents, the files the owner reads, and what the owner approved."""

import hashlib
import json
import shutil
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from corpus.chunk import Chunk, chunks
from corpus.extract import pages
from corpus.sources import Document

MAX_PASSAGES = 2000  # per corpus version, spec 4.4


class TooManyPassages(Exception):
    pass


def build_corpus(documents: list[Document], root: Path) -> list[Chunk]:
    result = []
    for document in documents:
        content = pages(document, root)
        for section in document.sections:
            result += chunks(document, section, content)
    return result


def _line(chunk: Chunk) -> str:
    return json.dumps(asdict(chunk), ensure_ascii=False, sort_keys=True) + "\n"


def passage_hash(chunks: list[Chunk]) -> str:
    return hashlib.sha256("".join(map(_line, chunks)).encode()).hexdigest()


def _by_document(chunks: list[Chunk]) -> dict[str, list[Chunk]]:
    grouped: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk.document_id, []).append(chunk)
    return grouped


def unapproved(chunks: list[Chunk], approved: dict[str, str]) -> list[str]:
    """Documents whose passages are not the ones the owner approved."""
    return sorted(name for name, own in _by_document(chunks).items() if approved.get(name) != passage_hash(own))


def summary(chunks: list[Chunk], topics: set[str]) -> str:
    total = Counter(chunk.topic for chunk in chunks)
    pairs = Counter((chunk.topic, chunk.document_id) for chunk in chunks)
    lines = [f"# Corpus: {len(chunks)} passages", "", "| Topic | Passages |", "|---|---|"]
    lines += [f"| {topic} | {total[topic]} |" for topic in sorted(topics)]
    lines += ["", "| Topic | Document | Passages |", "|---|---|---|"]
    lines += [f"| {topic} | {document} | {count} |" for (topic, document), count in sorted(pairs.items())]
    return "\n".join(lines) + "\n"


def _review(name: str, chunks: list[Chunk]) -> str:
    parts = [f"# {name}: {len(chunks)} passages"]
    for number, chunk in enumerate(chunks, 1):
        where = "web page" if chunk.page_start is None else f"PDF p. {chunk.page_start}-{chunk.page_end}"
        parts.append(f"## {number}. {chunk.topic} · {where} · {len(chunk.text)} characters\n\n```text\n{chunk.text}\n```")
    return "\n\n".join(parts) + "\n"


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def write_corpus(chunks: list[Chunk], topics: set[str], out: Path) -> None:
    if len(chunks) > MAX_PASSAGES:
        raise TooManyPassages(f"{len(chunks)} passages, at most {MAX_PASSAGES} per corpus version")
    shutil.rmtree(out / "review", ignore_errors=True)
    (out / "review").mkdir(parents=True)
    _write(out / "corpus.jsonl", "".join(map(_line, chunks)))
    _write(out / "summary.md", summary(chunks, topics))
    for name, own in _by_document(chunks).items():
        _write(out / "review" / f"{name}.md", _review(name, own))


def read_corpus(path: Path) -> list[Chunk]:
    return [Chunk(**json.loads(line)) for line in path.read_text(encoding="utf-8").split("\n") if line]
