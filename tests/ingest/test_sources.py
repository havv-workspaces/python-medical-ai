import hashlib

import pytest
import yaml

from corpus.sources import SourceError, load

TOPICS = {"viem-phoi", "xep-phoi"}


@pytest.fixture
def make(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"source")

    def build(sections=None, **changes):
        document = {
            "id": "a",
            "title": "A",
            "url": "https://example.org/a.pdf",
            "licence": "public domain",
            "issued": "2026",
            "file": "a.pdf",
            "sha256": hashlib.sha256(b"source").hexdigest(),
            "rights": "confirmed",
            "rights_basis": "owner, 2026-12-23",
            "sections": sections or [{"topic": "viem-phoi", "label": "Viêm phổi", "pages": [1, 3]}],
        }
        document.update(changes)
        path = tmp_path / "documents.yaml"
        path.write_text(yaml.safe_dump({"documents": [document]}, allow_unicode=True), encoding="utf-8")
        return path, tmp_path, TOPICS

    return build


def test_a_confirmed_document_is_read(make):
    [document] = load(*make(sections=[{
        "topic": "xep-phoi", "label": "Xẹp phổi", "pages": [2, 2], "only": "xẹp phổi",
        "keep_together": [{"page": 2, "start": "Bảng 1", "end": "cuối"}],
        "skip": [{"page": 2, "start": "Liều", "end": "ngày."}],
    }], replace={"ƣ": "ư"}))
    assert (document.id, document.replace) == ("a", {"ƣ": "ư"})
    [section] = document.sections
    assert (section.topic, section.pages, section.only) == ("xep-phoi", (2, 2), "xẹp phổi")
    assert (section.keep_together[0].page, section.keep_together[0].start) == (2, "Bảng 1")
    assert section.skip[0].end == "ngày."


@pytest.mark.parametrize("rights", ["pending", "denied"])
def test_rights_other_than_confirmed_are_refused(make, rights):
    with pytest.raises(SourceError, match="rights"):
        load(*make(rights=rights))


def test_file_that_changed_is_refused(make):
    with pytest.raises(SourceError, match="sha256"):
        load(*make(sha256="0" * 64))


def test_unknown_topic_is_refused(make):
    with pytest.raises(SourceError, match="topic"):
        load(*make(sections=[{"topic": "lao", "label": "Lao"}]))


@pytest.mark.parametrize("sections", [
    [{"topic": "viem-phoi", "label": "a", "pages": [1, 5]}, {"topic": "xep-phoi", "label": "b", "pages": [5, 8]}],
    [{"topic": "viem-phoi", "label": "a"}, {"topic": "xep-phoi", "label": "b"}],
])
def test_overlapping_page_ranges_in_one_document_are_refused(make, sections):
    with pytest.raises(SourceError, match="overlap"):
        load(*make(sections=sections))


def test_encyclopedia_urls_are_refused(make):
    with pytest.raises(SourceError, match="ency"):
        load(*make(url="https://medlineplus.gov/ency/article/000145.htm"))


def test_the_same_id_twice_is_refused(make):
    path, root, topics = make()
    text = path.read_text(encoding="utf-8")
    path.write_text(text + text.split("documents:\n", 1)[1], encoding="utf-8")
    with pytest.raises(SourceError, match="twice"):
        load(path, root, topics)


def test_a_transcript_is_found_beside_documents_yaml(make, tmp_path):
    path, _, topics = make(file="transcripts/t.md", sha256=hashlib.sha256(b"typed").hexdigest())
    (tmp_path / "transcripts").mkdir()
    (tmp_path / "transcripts" / "t.md").write_bytes(b"typed")
    [document] = load(path, tmp_path / "elsewhere", topics)
    assert (tmp_path / "elsewhere" / document.file).read_bytes() == b"typed"
