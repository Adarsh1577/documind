"""DocuMind web API (Day 6).

Run it from the project root:
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/docs for an interactive page where you can upload and ask.
"""

import re
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.ingest import chunk_pages, extract_pages
from app.llm import LLM, get_llm
from app.rag import answer_question
from app.schemas import AskRequest, AskResponse, HealthResponse, SourceOut, UploadResponse
from app.vectorstore import VectorStore

MAX_UPLOAD_MB = 20
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024


def safe_filename(name: str) -> str:
    """Keep only the file name (no folders) and replace unusual characters."""
    base = re.split(r"[\\/]", name or "")[-1]  # drop folders written with / or \
    return re.sub(r"[^A-Za-z0-9._-]+", "_", base)


def create_app(
    store: VectorStore | None = None,
    llm: LLM | None = None,
    upload_dir: str = "data/uploads",
) -> FastAPI:
    """Build the app. Tests pass in a fake store and LLM; normal runs create real ones lazily."""
    app = FastAPI(
        title="DocuMind",
        version="0.1.0",
        description="Upload PDFs and ask questions. Answers cite the page they came from.",
    )
    state: dict = {"store": store, "llm": llm}
    uploads = Path(upload_dir)

    def get_store() -> VectorStore:
        if state["store"] is None:
            state["store"] = VectorStore(path="chroma_db")
        return state["store"]

    def get_model() -> LLM:
        if state["llm"] is None:
            state["llm"] = get_llm()
        return state["llm"]

    @app.get("/health", response_model=HealthResponse)
    def health():
        return HealthResponse(status="ok", chunks_indexed=get_store().count())

    @app.post("/upload", response_model=UploadResponse)
    def upload(file: UploadFile = File(...)):
        name = safe_filename(file.filename or "")
        if not name.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported.")

        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"File is larger than {MAX_UPLOAD_MB} MB.")
        if not data.startswith(b"%PDF"):
            raise HTTPException(status_code=400, detail="This file is not a valid PDF.")

        uploads.mkdir(parents=True, exist_ok=True)
        path = uploads / name
        path.write_bytes(data)

        try:
            pages = extract_pages(path)
        except ValueError as error:  # no extractable text, e.g. a scanned PDF
            path.unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail=str(error))
        except Exception:
            path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Could not read this PDF.")

        chunks = chunk_pages(pages)
        doc_store = get_store()
        doc_store.delete_file(name)  # re-uploading a file replaces the old version
        doc_store.add_chunks(chunks)
        return UploadResponse(file=name, pages=len(pages), chunks=len(chunks))

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest):
        try:
            model = get_model()
        except RuntimeError as error:  # missing API key
            raise HTTPException(status_code=503, detail=str(error))

        try:
            result = answer_question(body.question, get_store(), model, k=body.k, file=body.file)
        except Exception as error:  # network, quota, bad key, renamed model...
            raise HTTPException(status_code=502, detail=f"The language model call failed: {error}")

        return AskResponse(
            answer=result.answer,
            found=result.found,
            sources=[
                SourceOut(file=s.file, page=s.page, score=s.score, text=s.text[:500])
                for s in result.sources
            ],
        )

    return app


app = create_app()
