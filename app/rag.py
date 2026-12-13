"""Retrieval-augmented answering: search the store, build a prompt, ask the LLM, return sources."""

from __future__ import annotations

from dataclasses import dataclass

from app.llm import LLM
from app.vectorstore import SearchResult, VectorStore

NOT_FOUND = "I couldn't find this in the document."

PROMPT_TEMPLATE = """You answer questions using ONLY the context below, which comes from the user's documents.

Rules:
- If the context does not contain the answer, reply with exactly: {not_found}
- Do not use outside knowledge and do not guess.
- Keep the answer short and clear.
- After each fact, cite its source in square brackets like [file.pdf, p.3].

Context:
{context}

Question: {question}

Answer:"""


@dataclass(frozen=True)
class Answer:
    answer: str
    sources: list[SearchResult]

    @property
    def found(self) -> bool:
        """False when the model said the document does not contain the answer."""
        return not self.answer.strip().startswith(NOT_FOUND)


def build_prompt(question: str, hits: list[SearchResult]) -> str:
    context = "\n\n".join(
        f"[Source {i}: {hit.file}, p.{hit.page}]\n{hit.text}" for i, hit in enumerate(hits, start=1)
    )
    return PROMPT_TEMPLATE.format(not_found=NOT_FOUND, context=context, question=question)


def answer_question(
    question: str,
    store: VectorStore,
    llm: LLM,
    k: int = 4,
    file: str | None = None,
) -> Answer:
    hits = store.search(question, k=k, file=file)
    if not hits:
        return Answer(answer=NOT_FOUND, sources=[])
    return Answer(answer=llm.generate(build_prompt(question, hits)), sources=hits)
