"""Thin wrapper around the LLM so the rest of the app never imports a provider directly.

To switch provider later (Groq, Ollama, ...), write another class with a
`generate(prompt) -> str` method and return it from `get_llm()`.
"""

from __future__ import annotations

import os
from typing import Protocol

from dotenv import load_dotenv

# Free-tier model at the time of writing. Override with GEMINI_MODEL in .env if Google renames it
# or you hit rate limits (for example try a "flash-lite" model).
DEFAULT_MODEL = "gemini-3.8-flash"


class LLM(Protocol):
    def generate(self, prompt: str) -> str: ...


class GeminiLLM:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL):
        from google import genai  # imported here so tests and other modules load without it

        self.client = genai.Client(api_key=api_key)
        self.model = model

    def generate(self, prompt: str) -> str:
        response = self.client.models.generate_content(model=self.model, contents=prompt)
        return (response.text or "").strip()


def get_llm() -> LLM:
    """Build the LLM from environment variables (.env is loaded automatically)."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and paste your key there."
        )
    return GeminiLLM(api_key=api_key, model=os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
