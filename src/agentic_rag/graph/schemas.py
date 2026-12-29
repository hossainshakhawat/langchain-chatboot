"""Structured-output schemas for the LLM stages."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DispatchPlan(BaseModel):
    """The dispatcher's answer: short, self-contained sub-questions."""

    sub_questions: list[str] = Field(description="1 to N short, self-contained search questions")
