"""Request and response models for the API (Pydantic validates them automatically)."""

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str
    chunks_indexed: int


class UploadResponse(BaseModel):
    file: str
    pages: int
    chunks: int


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=3, max_length=1000)
    file: str | None = Field(default=None, description="Only search inside this uploaded file")
    k: int = Field(default=4, ge=1, le=10, description="How many passages to retrieve")


class SourceOut(BaseModel):
    file: str
    page: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    found: bool
    sources: list[SourceOut]
