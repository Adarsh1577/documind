import pymupdf
import pytest

from app.ingest import chunk_pages, chunk_text, extract_pages, ingest_pdf


def make_pdf(path, page_texts):
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


def test_chunk_text_overlap_and_coverage():
    words = [f"w{i}" for i in range(100)]
    chunks = chunk_text(" ".join(words), size=30, overlap=10)
    assert chunks[0].split()[:3] == ["w0", "w1", "w2"]
    # second chunk starts 20 words in (size - overlap)
    assert chunks[1].split()[0] == "w20"
    # consecutive chunks share exactly `overlap` words
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]
    # every word appears in at least one chunk
    covered = {w for c in chunks for w in c.split()}
    assert covered == set(words)


def test_chunk_text_short_text_is_one_chunk():
    assert chunk_text("just a few words", size=50, overlap=5) == ["just a few words"]


def test_chunk_text_empty():
    assert chunk_text("   ", size=50, overlap=5) == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_chunk_text_rejects_bad_settings(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("some text", size=size, overlap=overlap)


def test_page_numbers_are_kept(tmp_path):
    pdf = make_pdf(tmp_path / "notes.pdf", ["Alpha page one.", "Beta page two.", "Gamma page three."])
    pages = extract_pages(pdf)
    assert [p.page for p in pages] == [1, 2, 3]
    assert "Beta" in pages[1].text

    chunks = chunk_pages(pages, size=50, overlap=5)
    assert {c.page for c in chunks} == {1, 2, 3}
    assert all(c.file == "notes.pdf" for c in chunks)
    assert chunks[0].chunk_id == "notes.pdf::p1::c0"


def test_blank_pages_are_skipped(tmp_path):
    pdf = make_pdf(tmp_path / "gap.pdf", ["First.", "", "Third."])
    assert [p.page for p in extract_pages(pdf)] == [1, 3]


def test_pdf_without_text_raises(tmp_path):
    pdf = make_pdf(tmp_path / "blank.pdf", [""])
    with pytest.raises(ValueError, match="scanned"):
        extract_pages(pdf)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_pages(tmp_path / "nope.pdf")


def test_ingest_pdf_long_page_gives_multiple_chunks(tmp_path):
    long_text = " ".join(f"word{i}" for i in range(400))
    pdf = make_pdf(tmp_path / "long.pdf", [long_text])
    chunks = ingest_pdf(pdf, size=100, overlap=20)
    assert len(chunks) > 1
    assert all(c.page == 1 for c in chunks)
