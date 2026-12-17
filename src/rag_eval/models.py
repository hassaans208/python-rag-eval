"""Pydantic models for the golden eval set and the RAG API's responses."""

from __future__ import annotations

from pydantic import BaseModel, Field


class GoldenCase(BaseModel):
    """One question/answer pair from the golden eval set."""

    id: int
    question: str
    expected_doc_title: str | None = None
    expected_keywords: list[str] = Field(default_factory=list)
    should_find: bool = True


class GoldenSet(BaseModel):
    cases: list[GoldenCase]


class Citation(BaseModel):
    ref: int | None = None
    document_id: int | None = None
    document_title: str | None = None
    chunk_id: int | None = None
    excerpt: str | None = None


class AskResponse(BaseModel):
    """Shape returned by laravel-rag-ollama's POST /api/ask."""

    success: bool
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    grounded: bool


class CaseResult(BaseModel):
    """Outcome of running a single golden case against the live API."""

    id: int
    question: str
    should_find: bool
    hit: bool | None = None
    passed: bool
    grounded: bool | None = None
    answer: str | None = None
    latency_ms: float
    error: str | None = None


class Summary(BaseModel):
    """Aggregate metrics across an eval run."""

    total_cases: int
    hit_eligible: int
    hits: int
    hit_rate_at_5: float
    passes: int
    pass_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    results: list[CaseResult] = Field(default_factory=list)
