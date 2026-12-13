# DocuMind

Ask questions about your PDFs and get answers that cite the exact page they came from.

> Status: work in progress (Week 1). Live demo, results and architecture diagram will be added as the project grows.

## Problem

Students and professionals spend hours searching long PDFs (syllabi, notes, papers) for one answer. Generic chatbots answer confidently without showing where the answer came from. DocuMind retrieves the relevant passages first, answers only from them, and shows the page number so every answer can be checked.

## Planned features

- [x] PDF text extraction with page numbers
- [x] Chunking with overlap
- [ ] Embeddings and vector search (ChromaDB)
- [ ] Answers with citations from an LLM
- [ ] FastAPI backend (`/upload`, `/ask`, `/health`)
- [ ] Streamlit UI
- [ ] Retrieval evaluation (hit rate@k on a labelled question set)
- [ ] Hybrid search (BM25 + vectors) and reranking
- [ ] Docker, CI, public deployment

## Results

_To be filled in during Week 2-3: retrieval hit rate@k for each configuration._

| Configuration | Hit rate@4 |
| --- | --- |
| Baseline (vector search) | TBD |

## Setup

```bash
git clone https://github.com/<your-username>/documind.git
cd documind
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                         # all tests should pass
```

Try the ingestion step on any PDF:

```bash
python -m app.ingest data/sample_pdfs/your-file.pdf
```

## Project structure

```
app/        backend code (ingest, embeddings, vector store, RAG, API)
eval/       labelled questions and evaluation script
frontend/   Streamlit UI
tests/      pytest tests
data/       sample PDFs (not committed)
```

## Tech stack

Python, FastAPI, PyMuPDF, sentence-transformers, ChromaDB, Streamlit, Docker, GitHub Actions.
