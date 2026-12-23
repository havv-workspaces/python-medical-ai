from corpus.extract import pages
from corpus.sources import Document, Section


def document(file, spans=(None,), replace=None):
    sections = [Section("viem-phoi", "Viêm phổi", span, None, []) for span in spans]
    return Document("d", "D", "https://example.org", "pd", None, file, "", "confirmed", "", replace or {}, sections)


def make_pdf(path, texts):
    """A small valid PDF with one line of Helvetica text per page."""
    count = len(texts)
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [%s] /Count %d >>" % (" ".join(f"{4 + 2 * i} 0 R" for i in range(count)), count),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(texts):
        stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET"
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents {5 + 2 * i} 0 R "
            "/Resources << /Font << /F1 3 0 R >> >> >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    body, offsets = b"%PDF-1.4\n", []
    for number, content in enumerate(objects, 1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{content}\nendobj\n".encode()
    xref = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    body += (
        f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{xref}"
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(body)}\n%%EOF\n"
    ).encode()
    path.write_bytes(body)


def test_pdf_page_numbers_start_at_one(tmp_path):
    make_pdf(tmp_path / "a.pdf", ["first page", "second page"])
    assert pages(document("a.pdf", [(1, 2)]), tmp_path) == [(1, "first page"), (2, "second page")]


def test_only_pages_of_a_section_are_returned(tmp_path):
    make_pdf(tmp_path / "a.pdf", ["one", "two", "three"])
    assert pages(document("a.pdf", [(3, 3), (1, 1)]), tmp_path) == [(1, "one"), (3, "three")]


MEDLINEPLUS = """<html><body><main><h2>Start Here</h2><p>Links elsewhere</p>
<div id="topic-summary"><h3>What is pneumonia?</h3>
<p>Pneumonia is an <a href="https://medlineplus.gov/x.html">infection</a> in one or
both of your <em>lungs</em>.</p><img src="a.png" alt="picture"><ul>
<li><a href="#">Fever</a></li><li>Chills</li></ul>
<p class="attribution">NIH: National Heart, Lung, and Blood Institute</p></div></main></body></html>"""


def test_medlineplus_keeps_only_the_topic_summary(tmp_path):
    (tmp_path / "a.html").write_text(MEDLINEPLUS, encoding="utf-8")
    assert pages(document("a.html"), tmp_path) == [(None, "\n".join([
        "## What is pneumonia?",
        "Pneumonia is an infection in one or both of your lungs.",
        "- Fever",
        "- Chills",
        "NIH: National Heart, Lung, and Blood Institute",
    ]))]


NHLBI = """<html><body><nav>Menu</nav><main>
<h1><span>Pneumonia </span><span>Causes</span></h1>
<div class="block block-addtoany"><span>Share</span></div>
<div class="block block-language"><h2>Language switcher</h2><ul><li>Español</li></ul></div>
<h2>Causes of pneumonia</h2><p>Germs can cause <span><a href="#">inflammation</a>
<span class="usa-modal"><span>inflammation (IN-fluh-MAY-shun): A reaction.</span></span></span>&nbsp;of your air sacs.</p>
<figure><iframe></iframe><figcaption>Watch this video.</figcaption></figure>
<h3>Bacteria</h3><p>Bacteria are common.</p><script>var a = 1;</script>
<nav class="book-navigation"><h4>Previous</h4></nav>
<div class="field--name-field-last-updated">Last updated on <time>2022</time></div>
</main><footer>Footer</footer></body></html>"""


def test_nhlbi_keeps_main_with_h2_as_headings(tmp_path):
    (tmp_path / "a.html").write_text(NHLBI, encoding="utf-8")
    assert pages(document("a.html"), tmp_path) == [(None, "\n".join([
        "## Causes of pneumonia",
        "Germs can cause inflammation of your air sacs.",
        "## Bacteria",
        "Bacteria are common.",
    ]))]


def test_transcript_pages_come_from_marks(tmp_path):
    (tmp_path / "t.md").write_text(
        "Typed by hand.\n<!-- page 8 -->\nNguy cơ thấp\nlâm sàng: ho\n<!-- page 9 -->\nBước hai.\n",
        encoding="utf-8",
    )
    assert pages(document("t.md", [(8, 9)]), tmp_path) == [(8, "Nguy cơ thấp\nlâm sàng: ho"), (9, "Bước hai.")]


def test_nhlbi_side_menu_and_promo_cards_are_left_out(tmp_path):
    (tmp_path / "a.html").write_text(
        """<main><div class="layout__region--first"><ul><li>MENU</li></ul></div>
        <div class="layout__region--second">
        <div class="block-field-blocknodehealth-topicsfield-component-sections"><p>Pneumonia is an infection.</p>
        <div class="component-callout-container"><p>Fact sheet</p><a>View the fact sheet</a></div></div></div></main>""",
        encoding="utf-8",
    )
    assert pages(document("a.html"), tmp_path) == [(None, "Pneumonia is an infection.")]


def test_pdf_text_outside_the_page_is_left_out(tmp_path):
    # The second line sits above the 200-point page: a reader never sees it.
    make_pdf(tmp_path / "a.pdf", ["seen ) Tj 0 300 Td (hidden"])
    assert pages(document("a.pdf", [(1, 1)]), tmp_path) == [(1, "seen")]


def test_a_copied_text_without_page_marks_has_no_page_numbers(tmp_path):
    (tmp_path / "t.md").write_text("Nodule: A growth or lump.\n", encoding="utf-8")
    assert pages(document("t.md"), tmp_path) == [(None, "Nodule: A growth or lump.")]
