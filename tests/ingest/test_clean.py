import pytest

from corpus.clean import BadText, clean, drop_references, drop_running_lines

FIX = {"ƣ": "ư", "Ƣ": "Ư"}


def test_broken_font_reads_as_vietnamese():
    assert clean("NGƢỜI BỆNH đƣợc", FIX) == "NGƯỜI BỆNH được"


def test_decomposed_text_is_composed():
    assert clean("pho\u0302\u0309i", {}) == "ph\u1ed5i"


@pytest.mark.parametrize("text", ["ngƣời", "NÖT", "a\ufffdb", "a\x07b", "a\ue000b"])
def test_leftover_broken_character_is_an_error(text):
    with pytest.raises(BadText):
        clean(text, {})


def test_wrapped_lines_are_joined():
    assert clean("khoang liên sườn hẹp \r\ndo xẹp phổi.", {}) == "khoang liên sườn hẹp do xẹp phổi."


def test_hyphen_mark_joins_the_word():
    assert clean("pulmo\x02\nnary edema", {}) == "pulmonary edema"
    assert clean("acute res\ufffepiratory failure", {}) == "acute respiratory failure"


def test_hyphen_mark_is_a_hyphen_in_vietnamese_text():
    assert clean("chụp X\ufffequang phổi của người bệnh", {}) == "chụp X-quang phổi của người bệnh"


@pytest.mark.parametrize("line", [
    "- Ho khan.", "+ Khoang liên sườn giãn", "• Đau ngực", "♦ Khó thở", "2.1. Lâm sàng",
    "## Treatment", "Bảng 1: Phân biệt", "II. CHẨN ĐOÁN",
])
def test_bullets_and_headings_keep_their_line(line):
    assert clean(f"Người bệnh có thể có các dấu hiệu\n{line}", {}).split("\n")[1] == line


def test_the_line_after_a_heading_is_not_joined_to_it():
    text = "1. ĐẠI CƯƠNG\nTràn dịch màng phổi là\ntình trạng có dịch."
    assert clean(text, {}) == "1. ĐẠI CƯƠNG\nTràn dịch màng phổi là tình trạng có dịch."


def test_a_wrapped_title_in_capitals_is_one_line():
    assert clean("HƯỚNG DẪN CHẨN ĐOÁN\nTRÀN DỊCH MÀNG PHỔI", {}) == "HƯỚNG DẪN CHẨN ĐOÁN TRÀN DỊCH MÀNG PHỔI"


def test_symbol_font_bullets_become_bullets():
    assert clean("\uf0b7 Đau ngực\n\uf02b Khó thở", {}) == "• Đau ngực\n+ Khó thở"


def test_page_number_line_is_dropped():
    assert clean("112\nTràn dịch.\n113", {}) == "Tràn dịch."
    assert clean("Liều dùng\n5\nngày.", {}) == "Liều dùng 5 ngày."


def test_lines_are_kept_as_they_are_when_not_rewrapped():
    assert clean("Nguy cơ thấp (<5%)\nlâm sàng: ho", {}, join=False) == "Nguy cơ thấp (<5%)\nlâm sàng: ho"


def test_references_are_dropped():
    pages = [
        "Thân bài.\nTÀI LIỆU THAM KHẢO\n1. Light R.W. (2007), Pleural Diseases",
        "2. Demmy T.L. (2010), J Clin Oncol",
        "3. Heffner J.E.\nQUY TRÌNH KỸ THUẬT THAY ỐNG NỘI KHÍ QUẢN\nNội dung mới.",
        "Text.\n5. References\n1. Ware L.B. (2005)",
    ]
    assert drop_references(pages) == [
        "Thân bài.", "", "QUY TRÌNH KỸ THUẬT THAY ỐNG NỘI KHÍ QUẢN\nNội dung mới.", "Text.",
    ]


def test_lines_repeated_at_page_edges_are_dropped():
    pages = [f"Adv. Respir. Med. 2023, 91 44{n}\nbody {n}\nsigned_{n}/07/2026 14:20:17" for n in (6, 7, 8)]
    assert drop_running_lines(pages) == ["body 6", "body 7", "body 8"]


def test_lines_seen_on_two_pages_stay():
    pages = ["2. CHẨN ĐOÁN\nmột", "2. CHẨN ĐOÁN\nhai"]
    assert drop_running_lines(pages) == pages


def test_headings_at_page_edges_are_never_running_lines():
    pages = [f"TÀI LIỆU THAM KHẢO\nbody {n}\n1. ĐẠI CƯƠNG" for n in (1, 2, 3)]
    assert drop_running_lines(pages) == pages


def test_a_line_on_a_few_of_many_pages_stays():
    pages = [f"đầu {w}\n- Viêm phổi." for w in "abc"] + [f"trang {w}\ncuối {w}" for w in "defghij"]
    assert drop_running_lines(pages) == pages
