"""Files that put one corpus version into D1 and Vectorize, and take it out again. Wrangler sends them."""

import hashlib
import json
import re
import urllib.request
from collections.abc import Callable
from pathlib import Path

from corpus.build import unapproved
from corpus.chunk import Chunk
from corpus.sources import Document

DIMENSION = 1024  # bge-m3
BATCH = 20  # texts in one POST /prepare
MAX_ID = 64  # bytes, Vectorize

Prepare = Callable[[list[str]], list[dict]]


class LoadError(Exception):
    pass


def over_http(url: str) -> Prepare:
    """`url` is the evaluation Worker; it embeds and folds, so fold() stays in one place."""

    def prepare(texts: list[str]) -> list[dict]:
        request = urllib.request.Request(
            f"{url}/prepare", json.dumps({"texts": texts}).encode(), {"content-type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)["items"]

    return prepare


def write_load(documents: list[Document], chunks: list[Chunk], approved: dict[str, str], version: str,
               folder: Path, prepare: Prepare) -> None:
    """Writes corpus.sql, vectors.ndjson and ids.json into `folder`. Safe to run again after a stop."""
    _check_version(version)
    _check_corpus(documents, chunks, approved)
    ids, number = [], {}
    for chunk in chunks:
        number[chunk.document_id] = number.get(chunk.document_id, 0) + 1
        ids.append(f"{version}-{chunk.document_id}-{number[chunk.document_id]:03d}")
        if len(ids[-1].encode()) > MAX_ID:
            raise LoadError(f"{ids[-1]}: an id is at most {MAX_ID} bytes")

    folder.mkdir(parents=True, exist_ok=True)
    prepared = _prepare_all([chunk.text for chunk in chunks], folder / "prepared.jsonl", prepare)

    sql = _delete(version)
    for d in documents:
        sql.append(
            "INSERT INTO documents (id, title, url, licence, issued, sha256) VALUES "
            f"({_values(d.id, d.title, d.url, d.licence, d.issued, d.sha256)}) ON CONFLICT(id) DO UPDATE SET "
            "title = excluded.title, url = excluded.url, licence = excluded.licence, "
            "issued = excluded.issued, sha256 = excluded.sha256;")
    vectors = []
    for id_, chunk in zip(ids, chunks):
        item = prepared[_sha256(chunk.text)]
        sql.append(
            "INSERT INTO chunks (id, document_id, corpus_version, topic, heading, page_start, page_end, text, sha256) "
            f"VALUES ({_values(id_, chunk.document_id, version, chunk.topic, chunk.heading, chunk.page_start, chunk.page_end, chunk.text, _sha256(chunk.text))});")
        sql.append(
            "INSERT INTO chunks_fts (chunk_id, corpus_version, topic, folded) "
            f"VALUES ({_values(id_, version, chunk.topic, item['folded'])});")
        vectors.append(json.dumps(
            {"id": id_, "values": item["vector"], "namespace": version, "metadata": {"topic": chunk.topic}}))

    _write(folder / "vectors.ndjson", "".join(f"{line}\n" for line in vectors))
    _write(folder / "ids.json", json.dumps(ids, indent=0) + "\n")
    _write(folder / "corpus.sql", "".join(f"{line}\n" for line in sql))


def write_unload(version: str, folder: Path) -> None:
    """unload.sql removes this version from D1; the vectors go by the ids of ids.json."""
    _check_version(version)
    folder.mkdir(parents=True, exist_ok=True)
    sql = _delete(version) + ["DELETE FROM documents WHERE id NOT IN (SELECT document_id FROM chunks);"]
    _write(folder / "unload.sql", "".join(f"{line}\n" for line in sql))


def _check_version(version: str) -> None:
    if not re.fullmatch(r"v[1-9][0-9]*", version):
        raise LoadError(f"{version!r}: a version is v1, v2, …")


def _check_corpus(documents: list[Document], chunks: list[Chunk], approved: dict[str, str]) -> None:
    listed = {d.id for d in documents}
    built = {c.document_id for c in chunks}
    if listed - built:
        raise LoadError(f"no passage of {', '.join(sorted(listed - built))}: build again")
    if built - listed:
        raise LoadError(f"not in documents.yaml: {', '.join(sorted(built - listed))}")
    if waiting := unapproved(chunks, approved):
        raise LoadError(f"not approved: {', '.join(waiting)}")


def _prepare_all(texts: list[str], cache: Path, prepare: Prepare) -> dict[str, dict]:
    """By text hash. Every batch is kept as it arrives, so a stopped run does not pay twice."""
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").split("\n"):
            try:
                item = json.loads(line)
            except ValueError:  # the last line of a run that was killed
                continue
            done[item["sha256"]] = item
    missing = [text for text in dict.fromkeys(texts) if _sha256(text) not in done]
    for start in range(0, len(missing), BATCH):
        batch = missing[start : start + BATCH]
        items = prepare(batch)
        if len(items) != len(batch) or any(len(item["vector"]) != DIMENSION for item in items):
            raise LoadError(f"/prepare must answer {len(batch)} vectors of {DIMENSION} numbers")
        rows = [{"sha256": _sha256(text), "vector": item["vector"], "folded": item["folded"]}
                for text, item in zip(batch, items)]
        with cache.open("a", encoding="utf-8", newline="\n") as file:
            file.write("".join(f"\n{json.dumps(row)}" for row in rows))
        done.update({row["sha256"]: row for row in rows})
    return done


def _delete(version: str) -> list[str]:
    return [f"DELETE FROM {table} WHERE corpus_version = '{version}';" for table in ("chunks_fts", "chunks")]


def _values(*values) -> str:
    def literal(value) -> str:
        if value is None:
            return "NULL"
        if isinstance(value, int):
            return str(value)
        return "'" + value.replace("'", "''") + "'"

    return ", ".join(map(literal, values))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")
