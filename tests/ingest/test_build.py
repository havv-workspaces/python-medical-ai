import hashlib
import json

import pytest
import yaml

from corpus.__main__ import main
from corpus.build import TooManyPassages, passage_hash, summary, unapproved, write_corpus
from corpus.chunk import Chunk


def chunk(document, text="a", topic="viem-phoi"):
    return Chunk(document, topic, None, 1, 1, text)


@pytest.fixture
def project(tmp_path):
    """Two transcript documents, their documents.yaml and topics.json."""
    documents = []
    for name in ("one", "two"):
        file = tmp_path / f"{name}.md"
        file.write_text(f"<!-- page 1 -->\nNội dung của {name}.\n", encoding="utf-8")
        documents.append({
            "id": name, "title": name, "url": "https://example.org", "licence": "pd", "file": file.name,
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(), "rights": "confirmed", "rights_basis": "owner",
            "sections": [{"topic": "viem-phoi", "label": "Viêm phổi"}],
        })
    (tmp_path / "documents.yaml").write_text(yaml.safe_dump({"documents": documents}), encoding="utf-8")
    (tmp_path / "topics.json").write_text('[{"id": "viem-phoi"}, {"id": "xep-phoi"}]', encoding="utf-8")

    def run(command, *rest):
        options = ["--documents", str(tmp_path / "documents.yaml"), "--out", str(tmp_path / "out"),
                   "--approved", str(tmp_path / "approved.json")]
        if command == "build":
            options += ["--files", str(tmp_path), "--topics", str(tmp_path / "topics.json")]
        main([command, *options, *rest])

    run.root = tmp_path
    return run


def test_building_twice_gives_the_same_bytes(project):
    def outputs():
        project("build")
        return {path.relative_to(project.root): path.read_bytes() for path in (project.root / "out").rglob("*.*")}

    first = outputs()
    assert {str(path).replace("\\", "/") for path in first} == {
        "out/corpus.jsonl", "out/summary.md", "out/review/one.md", "out/review/two.md"}
    assert outputs() == first
    assert "Viêm phổi\nNội dung của one." in first[next(p for p in first if p.name == "one.md")].decode()


def test_approve_records_the_passages_that_were_built(project):
    project("build")
    project("approve", "one")
    approved = json.loads((project.root / "approved.json").read_text(encoding="utf-8"))
    assert list(approved) == ["one"]
    project("approve", "two")
    assert set(json.loads((project.root / "approved.json").read_text(encoding="utf-8"))) == {"one", "two"}


def test_approving_an_unknown_document_is_an_error(project):
    project("build")
    with pytest.raises(SystemExit, match="three"):
        project("approve", "three")


def test_changed_passage_makes_its_document_unapproved_and_no_other():
    before = [chunk("one", "a"), chunk("one", "b"), chunk("two", "c")]
    approved = {name: passage_hash([c for c in before if c.document_id == name]) for name in ("one", "two")}
    assert unapproved(before, approved) == []
    assert unapproved([chunk("one", "a"), chunk("one", "B"), chunk("two", "c")], approved) == ["one"]


def test_new_document_is_unapproved():
    assert unapproved([chunk("one")], {}) == ["one"]


def test_more_than_2000_passages_is_an_error(tmp_path):
    with pytest.raises(TooManyPassages, match="2001"):
        write_corpus([chunk("one")] * 2001, {"viem-phoi"}, tmp_path)


def test_summary_lists_a_topic_with_no_passage():
    text = summary([chunk("one")], {"viem-phoi", "xep-phoi"})
    assert "| xep-phoi | 0 |" in text
    assert "| viem-phoi | 1 |" in text
