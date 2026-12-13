"""Try retrieval from the terminal (Day 4).

    python -m app.search data/sample_pdfs/plan.pdf "when does week 5 start"

The first run downloads the embedding model (~90 MB) and may take a minute.
"""

from __future__ import annotations

import sys
from pathlib import Path

from app.ingest import ingest_pdf
from app.vectorstore import VectorStore


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit('Usage: python -m app.search <path-to-pdf> "<your question>" [k]')

    pdf_path, question = sys.argv[1], sys.argv[2]
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 4

    store = VectorStore(path="chroma_db")
    chunks = ingest_pdf(pdf_path)
    store.add_chunks(chunks)
    print(f"Indexed {len(chunks)} chunks from {Path(pdf_path).name} (store now holds {store.count()})\n")

    print(f'Question: "{question}"\n')
    for rank, hit in enumerate(store.search(question, k=k, file=Path(pdf_path).name), start=1):
        snippet = hit.text[:220] + ("..." if len(hit.text) > 220 else "")
        print(f"{rank}. page {hit.page}  (score {hit.score})\n   {snippet}\n")


if __name__ == "__main__":
    main()
