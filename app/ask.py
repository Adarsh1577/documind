"""Ask a question about a PDF from the terminal (Day 5).

    python -m app.ask data/sample_pdfs/plan.pdf "when does week 5 start?"

Needs GEMINI_API_KEY in your .env file (see .env.example).
"""

from __future__ import annotations

import sys
from pathlib import Path

from app.ingest import ingest_pdf
from app.llm import get_llm
from app.rag import answer_question
from app.vectorstore import VectorStore


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit('Usage: python -m app.ask <path-to-pdf> "<your question>"')

    pdf_path, question = sys.argv[1], sys.argv[2]
    name = Path(pdf_path).name

    try:
        llm = get_llm()
    except RuntimeError as error:
        sys.exit(f"Setup problem: {error}")

    store = VectorStore(path="chroma_db")
    store.add_chunks(ingest_pdf(pdf_path))

    try:
        result = answer_question(question, store, llm, file=name)
    except Exception as error:  # network, quota, bad key, renamed model...
        sys.exit(f"The LLM call failed: {error}")

    print(f"\nQuestion: {question}\n")
    print(f"Answer:\n{result.answer}\n")
    if result.found:
        print("Sources used:")
        for hit in result.sources:
            print(f"  - {hit.file}, page {hit.page} (score {hit.score})")


if __name__ == "__main__":
    main()
