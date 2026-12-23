import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from corpus import load as loader
from corpus.__main__ import main
from corpus.build import passage_hash
from corpus.chunk import Chunk
from corpus.sources import Document

# The real schema, from the rust repo next to this one.
SCHEMA = Path(__file__).resolve().parents[5] / "rust/apps/medical-ai/migrations/0001_corpus.sql"


def document(name, title="Tiêu đề"):
    return Document(name, title, "https://example.org", "pd", None, f"{name}.md", "f" * 64, "confirmed", "owner", {}, [])


def chunk(name, text="Đông đặc", topic="viem-phoi"):
    return Chunk(name, topic, None, 1, 2, text)


def approve(chunks):
    names = {c.document_id for c in chunks}
    return {name: passage_hash([c for c in chunks if c.document_id == name]) for name in names}


class Prepare:
    """Stands for POST /prepare and records what it was asked."""

    def __init__(self, size=1024, fail_after=None):
        self.asked, self.batches, self.size, self.fail_after = [], [], size, fail_after

    def __call__(self, texts):
        if self.fail_after is not None and len(self.batches) == self.fail_after:
            raise OSError("network")
        self.batches.append(len(texts))
        self.asked += texts
        return [{"vector": [0.5] * self.size, "folded": f"folded {text}"} for text in texts]


def write(tmp_path, chunks, version="v1", documents=None, approved=None, prepare=None):
    documents = documents or [document(name) for name in dict.fromkeys(c.document_id for c in chunks)]
    folder = tmp_path / version
    loader.write_load(documents, chunks, approve(chunks) if approved is None else approved, version, folder,
                      prepare or Prepare())
    return folder


def database():
    if not SCHEMA.exists():
        pytest.skip("the rust repo with the schema is not checked out")
    db = sqlite3.connect(":memory:")
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(SCHEMA.read_text(encoding="utf-8"))
    return db


def run(db, folder, name="corpus.sql"):
    db.executescript((folder / name).read_text(encoding="utf-8"))


def count(db, table, version):
    return db.execute(f"SELECT count(*) FROM {table} WHERE corpus_version = ?", (version,)).fetchone()[0]


def test_unapproved_document_stops_the_load(tmp_path):
    chunks = [chunk("one"), chunk("two")]
    prepare = Prepare()
    with pytest.raises(loader.LoadError, match="two"):
        write(tmp_path, chunks, approved=approve(chunks[:1]), prepare=prepare)
    assert not (tmp_path / "v1").exists() and not prepare.asked


def test_document_without_a_passage_stops_the_load(tmp_path):
    with pytest.raises(loader.LoadError, match="two"):
        write(tmp_path, [chunk("one")], documents=[document("one"), document("two")])


def test_passage_of_an_unlisted_document_stops_the_load(tmp_path):
    with pytest.raises(loader.LoadError, match="two"):
        write(tmp_path, [chunk("one"), chunk("two")], documents=[document("one")])


def test_ids_carry_version_and_fit_64_bytes(tmp_path):
    folder = write(tmp_path, [chunk("byt-2131-copd-2026", str(n)) for n in range(12)])
    ids = json.loads((folder / "ids.json").read_text(encoding="utf-8"))
    assert ids[0] == "v1-byt-2131-copd-2026-001" and ids[-1] == "v1-byt-2131-copd-2026-012"
    with pytest.raises(loader.LoadError, match="64"):
        write(tmp_path, [chunk("x" * 58)], version="v2")


def test_vector_line(tmp_path):
    folder = write(tmp_path, [chunk("one", topic="tran-khi")])
    [line] = (folder / "vectors.ndjson").read_text(encoding="utf-8").splitlines()
    assert json.loads(line) == {"id": "v1-one-001", "values": [0.5] * 1024, "namespace": "v1",
                                "metadata": {"topic": "tran-khi"}}


def test_wrong_dimension_is_an_error(tmp_path):
    with pytest.raises(loader.LoadError, match="1024"):
        write(tmp_path, [chunk("one")], prepare=Prepare(size=1023))
    # nothing wrong is kept for the next run
    prepare = Prepare()
    write(tmp_path, [chunk("one")], prepare=prepare)
    assert prepare.asked == ["Đông đặc"]


def test_sql_quotes_text(tmp_path):
    db = database()
    text = "O'Brien'; DROP TABLE chunks;--\ndòng hai"
    run(db, write(tmp_path, [chunk("one", text)], documents=[document("one", "Tiêu đề 'trích'")]))
    assert db.execute("SELECT text, sha256, heading, page_start, page_end FROM chunks").fetchall() == [
        (text, hashlib.sha256(text.encode()).hexdigest(), None, 1, 2)]
    assert db.execute("SELECT title, issued FROM documents").fetchall() == [("Tiêu đề 'trích'", None)]
    assert db.execute("SELECT chunk_id, folded FROM chunks_fts").fetchall() == [("v1-one-001", f"folded {text}")]


def test_loading_twice_leaves_one_copy(tmp_path):
    db = database()
    folder = write(tmp_path, [chunk("one", "a"), chunk("one", "b")])
    run(db, folder)
    run(db, folder)
    assert count(db, "chunks", "v1") == 2 and count(db, "chunks_fts", "v1") == 2
    assert db.execute("SELECT count(*) FROM documents").fetchone()[0] == 1


def test_two_versions_live_side_by_side(tmp_path):
    db = database()
    run(db, write(tmp_path, [chunk("one", "a")]))
    run(db, write(tmp_path, [chunk("one", "a2")], version="v2", documents=[document("one", "Tên mới")]))
    assert count(db, "chunks", "v1") == 1 and count(db, "chunks", "v2") == 1
    assert db.execute("SELECT title FROM documents").fetchall() == [("Tên mới",)]


def test_unload_removes_only_its_version(tmp_path):
    db = database()
    first = write(tmp_path, [chunk("one"), chunk("old")])
    run(db, first)
    run(db, write(tmp_path, [chunk("one")], version="v2"))
    loader.write_unload("v1", first)
    run(db, first, "unload.sql")
    assert count(db, "chunks", "v1") == 0 and count(db, "chunks_fts", "v1") == 0
    assert count(db, "chunks", "v2") == 1 and count(db, "chunks_fts", "v2") == 1
    assert db.execute("SELECT id FROM documents").fetchall() == [("one",)]


def test_prepared_vectors_are_reused(tmp_path):
    chunks = [chunk("one", str(n)) for n in range(45)]
    stopped = Prepare(fail_after=2)
    with pytest.raises(OSError):
        write(tmp_path, chunks, prepare=stopped)
    assert stopped.batches == [20, 20] and not (tmp_path / "v1" / "corpus.sql").exists()
    rest = Prepare()
    folder = write(tmp_path, chunks, prepare=rest)
    assert rest.asked == [str(n) for n in range(40, 45)]
    assert len((folder / "vectors.ndjson").read_text(encoding="utf-8").splitlines()) == 45
    again = Prepare()
    write(tmp_path, chunks, prepare=again)
    assert not again.asked


def test_version_must_look_like_a_version(tmp_path):
    for bad in ("1", "v1'; --", "../v1", ""):
        with pytest.raises(loader.LoadError, match="version"):
            loader.write_unload(bad, tmp_path)


def test_load_command_checks_the_source_files(tmp_path, monkeypatch):
    source = tmp_path / "one.md"
    source.write_text("<!-- page 1 -->\nNội dung.\n", encoding="utf-8")
    (tmp_path / "documents.yaml").write_text(
        "documents:\n  - {id: one, title: T, url: 'https://example.org', licence: pd, file: one.md,"
        f" sha256: {hashlib.sha256(source.read_bytes()).hexdigest()}, rights: confirmed, rights_basis: owner,"
        " sections: [{topic: viem-phoi, label: V}]}\n", encoding="utf-8")
    (tmp_path / "topics.json").write_text('[{"id": "viem-phoi"}]', encoding="utf-8")
    monkeypatch.setattr(loader, "over_http", lambda url: Prepare())
    common = ["--documents", str(tmp_path / "documents.yaml"), "--out", str(tmp_path / "out"),
              "--approved", str(tmp_path / "approved.json")]
    files = ["--files", str(tmp_path), "--topics", str(tmp_path / "topics.json")]
    main(["build", *common, *files])
    main(["approve", "one", *common])
    main(["load", "--version", "v1", *common, *files])
    assert (tmp_path / "out/load/v1/corpus.sql").exists()
    main(["unload", "--version", "v1", *common])
    assert (tmp_path / "out/load/v1/unload.sql").exists()
    source.write_text("<!-- page 1 -->\nĐã đổi.\n", encoding="utf-8")
    with pytest.raises(Exception, match="sha256"):
        main(["load", "--version", "v1", *common, *files])
