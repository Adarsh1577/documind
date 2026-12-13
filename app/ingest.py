"""PDF ingestion: PDF -> pages -> chunks, keeping page numbers for citations.

Run from the project root to try it on a PDF:
    python -m app.ingest data/sample_pdfs/yourfile.pdf
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pymupdf  # PyMuPDF

# Sizes are in words for now (roughly 0.75 words per token, so 350 words ~ 470 tokens).
# We can swap in a real tokenizer later and compare results in the eval.
DEFAULT_CHUNK_SIZE = 350
DEFAULT_OVERLAP = 60


@dataclass(frozen=True)
class Page:
    file: str
    page: int  # 1-based, matches what a human sees in a PDF viewer
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<file>::p<page>::c<index>"
    file: str
    page: int
    text: str


def extract_pages(pdf_path: str | Path) -> list[Page]:
    """Return one Page per PDF page that has extractable text."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    pages: list[Page] = []
    with pymupdf.open(path) as doc:
        for index, pdf_page in enumerate(doc, start=1):
            text = " ".join(pdf_page.get_text("text").split())  # collapse whitespace
            if text:
                pages.append(Page(file=path.name, page=index, text=text))

    if not pages:
        raise ValueError(
            f"No extractable text in {path.name}. It may be a scanned PDF (needs OCR)."
        )
    return pages


def chunk_text(
    text: str, size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP
) -> list[str]:
    """Split text into windows of `size` words, each sharing `overlap` words with the previous."""
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    words = text.split()
    if not words:
        return []

    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        window = words[start : start + size]
        chunks.append(" ".join(window))
        if start + size >= len(words):  # last window reached the end
            break
    return chunks


def chunk_pages(
    pages: list[Page], size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP
) -> list[Chunk]:
    """Chunk each page separately so every chunk maps to exactly one page number."""
    chunks: list[Chunk] = []
    for page in pages:
        for i, piece in enumerate(chunk_text(page.text, size, overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{page.file}::p{page.page}::c{i}",
                    file=page.file,
                    page=page.page,
                    text=piece,
                )
            )
    return chunks


def ingest_pdf(
    pdf_path: str | Path,
    size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Full pipeline for one PDF: extract pages, then chunk them."""
    return chunk_pages(extract_pages(pdf_path), size, overlap)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m app.ingest <path-to-pdf>")
    result = ingest_pdf(sys.argv[1])
    pages_seen = sorted({c.page for c in result})
    print(f"{len(result)} chunks from {len(pages_seen)} pages")
    for chunk in result[:3]:
        print(f"\n[{chunk.chunk_id}]\n{chunk.text[:300]}...")
