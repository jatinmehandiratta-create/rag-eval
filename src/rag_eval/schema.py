"""The response contract.

Same premise as the rubric-chat sibling project: an answer that cannot point at its
evidence is an abstention, and the type system should say so rather than a reviewer.
"""
from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class Verdict(StrEnum):
    ANSWERED = "answered"
    ABSTAINED = "abstained"


class Source(BaseModel):
    doc_id: str
    chunk_id: str
    heading: str = ""
    score: float
    text: str = Field(max_length=2000)


class Answer(BaseModel):
    verdict: Verdict
    reply: str = Field(min_length=1, max_length=2000)
    sources: list[Source] = Field(default_factory=list)

    @field_validator("sources")
    @classmethod
    def answered_must_have_sources(cls, v, info):
        if info.data.get("verdict") == Verdict.ANSWERED and not v:
            raise ValueError("verdict=answered requires at least one source")
        return v


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class Reply(BaseModel):
    answer: Answer
    retrieval: RetrievalDebug


class RetrievalDebug(BaseModel):
    """Returned with every answer, because a RAG system you cannot inspect is a RAG system
    you cannot debug. Shows what was retrieved and whether it cleared the score floor."""
    top_k: int
    score_floor: float
    best_score: float
    considered: list[str]
    passed_floor: bool
    chunker: str
    embed_model: str
    chat_model: str


Reply.model_rebuild()
