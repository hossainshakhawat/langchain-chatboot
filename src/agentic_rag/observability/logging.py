"""structlog setup. Fields: ts, level, event, request_id, node, task_id, attempt, latency_ms, status, error_code."""

from __future__ import annotations

import hashlib
import logging
import sys
from typing import Any, TextIO

import structlog


def _sha8(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def question_fields(question: str, *, log_text: bool) -> dict[str, Any]:
    fields: dict[str, Any] = {"question_len": len(question), "question_sha8": _sha8(question)}
    if log_text:
        fields["question"] = question
    return fields


def text_fields(text: str, *, log_text: bool) -> dict[str, Any]:
    fields: dict[str, Any] = {"text_len": len(text), "text_sha8": _sha8(text)}
    if log_text:
        fields["text"] = text
    return fields


def configure_logging(*, level: str = "INFO", fmt: str = "json", stream: TextIO | None = None) -> None:
    renderer: Any = (
        structlog.processors.JSONRenderer() if fmt == "json" else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,  # an ingest run binds its request_id here
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", key="ts"),
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelNamesMapping()[level.upper()]),
        logger_factory=structlog.PrintLoggerFactory(file=stream or sys.stdout),
        cache_logger_on_first_use=False,
    )
