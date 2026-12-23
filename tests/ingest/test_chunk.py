import pytest

from corpus.chunk import ChunkError, chunks
from corpus.sources import Document, Section, Span

DOC = Document("byt-x", "X", "https://example.org", "pd", None, "x.pdf", "", "confirmed", "", {}, [])


def section(**changes):
    values = {"topic": "viem-phoi", "label": "Viêm phổi", "pages": None, "only": None, "keep_together": [], "skip": []}
    return Section(**{**values, **changes})


def words(prefix, count):
    """`count` different words, 7 characters each with the space."""
    return " ".join(f"{prefix}{n:05d}" for n in range(count))


def body(chunk):
    return chunk.text.split("\n", 1)[1]


def test_no_chunk_is_longer_than_1500():
    out = chunks(DOC, section(), [(1, "1. ĐẠI CƯƠNG\n" + words("a", 800))])
    assert len(out) > 4
    assert all(len(c.text) <= 1500 for c in out)


def test_splits_at_headings_before_length():
    out = chunks(DOC, section(), [(1, f"1. MỘT\n{words('a', 60)}\n2. HAI\n{words('b', 60)}")])
    assert [c.heading for c in out] == ["1. MỘT", "2. HAI"]
    assert "b00000" not in out[0].text and "a00000" not in out[1].text


def test_a_title_in_capitals_is_a_heading():
    out = chunks(DOC, section(), [(1, f"{words('a', 60)}\nTRÀN KHÍ MÀNG PHỔI\n{words('b', 60)}")])
    assert [c.heading for c in out] == [None, "TRÀN KHÍ MÀNG PHỔI"]


def test_a_heading_with_under_400_characters_joins_the_next():
    out = chunks(DOC, section(), [(1, f"1. MỘT\nngắn.\n2. HAI\n{words('b', 60)}")])
    [chunk] = out
    assert chunk.heading == "2. HAI"
    assert "1. MỘT" in chunk.text and "ngắn." in chunk.text


def test_a_short_last_heading_joins_the_one_before():
    out = chunks(DOC, section(), [(1, f"1. MỘT\n{words('a', 60)}\n2. HAI\nngắn.")])
    [chunk] = out
    assert chunk.heading == "1. MỘT" and "ngắn." in chunk.text


def test_overlap_is_180_characters_from_a_word_start():
    first, second, *_ = chunks(DOC, section(), [(1, "1. MỘT\n" + words("a", 400))])
    shared = body(second)[: body(second).index(body(first)[-8:]) + 8]
    assert body(first).endswith(shared)
    assert 170 <= len(shared) <= 180
    assert shared.startswith("a0")


def test_overlap_never_crosses_a_heading():
    out = chunks(DOC, section(), [(1, f"1. MỘT\n{words('a', 300)}\n2. HAI\n{words('b', 60)}")])
    assert not any("a0" in c.text and "b0" in c.text for c in out)


@pytest.mark.parametrize("line", ["5 tuổi và người lớn trên 75 tuổi.", "24 - 48 giờ."])
def test_a_number_at_line_start_is_not_a_heading(line):
    out = chunks(DOC, section(), [(1, f"1. MỘT\n{words('a', 60)}\n{line}\n{words('b', 60)}")])
    assert [c.heading for c in out] == ["1. MỘT"]


def test_page_range_covers_the_text():
    [chunk] = chunks(DOC, section(pages=(12, 13)), [(11, "trước."), (12, "1. MỘT\ntrang mười hai"), (13, "trang mười ba")])
    assert (chunk.page_start, chunk.page_end) == (12, 13)
    assert "trước" not in chunk.text


def test_html_has_no_page_numbers():
    [chunk] = chunks(DOC, section(), [(None, "## What is it?\nA lung infection.")])
    assert (chunk.page_start, chunk.page_end, chunk.heading) == (None, None, "What is it?")
    assert chunk.text == "Viêm phổi: What is it?\nA lung infection."


def test_kept_together_span_is_one_chunk_up_to_3000():
    table = f"Bảng 1\n{words('t', 300)}\nhết bảng"
    pages = [(7, f"1. MỘT\n{words('a', 60)}\n{table}\n{words('b', 60)}")]
    kept = section(keep_together=[Span(7, "Bảng 1", "hết bảng")])
    [chunk] = [c for c in chunks(DOC, kept, pages) if "t00000" in c.text]
    assert body(chunk) == table
    assert len(chunk.text) > 1500

    long = [(7, f"Bảng 1\n{words('t', 500)}\nhết bảng")]
    with pytest.raises(ChunkError, match="byt-x.*7"):
        chunks(DOC, kept, long)


def test_kept_together_span_that_is_not_found_is_an_error():
    with pytest.raises(ChunkError, match="not found"):
        chunks(DOC, section(keep_together=[Span(1, "Bảng 9", "hết")]), [(1, "chữ.")])


def test_only_keeps_passages_with_the_phrase():
    pages = [(1, f"1. MỘT\n{words('a', 60)} Xẹp phổi.\n2. HAI\n{words('b', 60)}")]
    out = chunks(DOC, section(only="xẹp phổi"), pages)
    assert [c.heading for c in out] == ["1. MỘT"]


def test_first_line_names_the_disease():
    for chunk in chunks(DOC, section(), [(1, "2.3. Điều trị\n" + words("a", 500))]):
        assert chunk.text.split("\n")[0] == "Viêm phổi: 2.3. Điều trị"
        assert (chunk.document_id, chunk.topic) == ("byt-x", "viem-phoi")


def test_every_word_of_the_section_is_in_some_chunk():
    text = f"TIÊU ĐỀ CHƯƠNG MỘT\n1. MỘT\n{words('a', 500)}\n2. HAI\n{words('b', 20)}\n3. BA\n{words('c', 250)}\nBảng 1\nx y\nhết\nđuôi."
    out = chunks(DOC, section(keep_together=[Span(1, "Bảng 1", "hết")]), [(1, text)])
    together = "\n".join(c.text for c in out).split()
    assert set(text.split()) <= set(together)


def test_only_looks_past_the_label():
    out = chunks(DOC, section(label="Xẹp phổi", only="xẹp phổi"), [(1, f"1. MỘT\n{words('a', 60)}")])
    assert out == []


def test_skipped_text_is_left_out_across_pages():
    pages = [(1, f"1. MỘT\n{words('a', 60)}\nLiều: 5 mg"), (2, f"mỗi ngày. Hết liều\n{words('b', 60)}"), (3, words("c", 20))]
    out = chunks(DOC, section(skip=[Span(1, "Liều:", "Hết liều")]), pages)
    together = "\n".join(c.text for c in out)
    assert "mg" not in together and "mỗi ngày" not in together
    assert "a00059" in together and "b00000" in together
    assert (out[0].page_start, out[-1].page_end) == (1, 3)


def test_page_numbers_follow_the_text_after_a_skip():
    pages = [(1, f"{words('x', 300)}\nhết."), (2, f"1. HAI\n{words('b', 60)}")]
    out = chunks(DOC, section(skip=[Span(1, "x00000", "hết.")]), pages)
    [chunk] = out
    assert (chunk.page_start, chunk.page_end, chunk.heading) == (2, 2, "1. HAI")


def test_skipped_text_that_is_not_found_is_an_error():
    with pytest.raises(ChunkError, match="byt-x.*1.*not found"):
        chunks(DOC, section(skip=[Span(1, "Liều", "hết")]), [(1, "chữ.")])


def test_first_line_names_the_parent_heading():
    text = f"2.5. Thở oxy dài hạn\n{words('a', 60)}\n2.5.2. Chỉ định\n{words('b', 60)}"
    first, second = chunks(DOC, section(), [(1, text)])
    assert first.text.split("\n")[0] == "Viêm phổi: 2.5. Thở oxy dài hạn"
    assert second.text.split("\n")[0] == "Viêm phổi: 2.5. Thở oxy dài hạn › 2.5.2. Chỉ định"
    assert second.heading == "2.5.2. Chỉ định"


def test_only_a_heading_with_a_prefix_number_is_a_parent():
    text = f"1.3. Chẩn đoán\n{words('a', 60)}\n2.1. Điều trị\n{words('b', 60)}"
    _, second = chunks(DOC, section(), [(1, text)])
    assert second.text.split("\n")[0] == "Viêm phổi: 2.1. Điều trị"
