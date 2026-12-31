"""M1.2: logging (observability rules, row X6). Logs carry hashes and lengths, never text by default."""

from __future__ import annotations

import json

import pytest
import structlog

from agentic_rag.observability.logging import configure_logging, question_fields, text_fields


def test_question_fields_hold_length_and_hash_not_text() -> None:
    fields = question_fields("what is the secret plan?", log_text=False)
    assert fields["question_len"] == 24
    assert len(fields["question_sha8"]) == 8
    assert "question" not in fields and "secret" not in json.dumps(fields)


def test_question_text_is_logged_only_when_enabled() -> None:
    assert question_fields("hello", log_text=True)["question"] == "hello"


def test_text_fields_for_chunks_never_include_text_by_default() -> None:
    fields = text_fields("chunk body", log_text=False)
    assert set(fields) == {"text_len", "text_sha8"}


def test_json_logs_have_the_contract_fields(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", fmt="json")
    structlog.get_logger().info("query_started", request_id="r1", node="dispatcher")
    record = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert record["event"] == "query_started"
    assert record["level"] == "info"
    assert record["request_id"] == "r1" and record["node"] == "dispatcher"
    assert "ts" in record


def test_only_the_request_id_is_taken_from_the_bound_context(capsys: pytest.CaptureFixture[str]) -> None:
    """Review: every bound field was merged, so a document_text bound by the caller reached each log line."""
    configure_logging(level="INFO", fmt="json")
    with structlog.contextvars.bound_contextvars(request_id="run-1", document_text="CANARY-TEXT", user="anna"):
        structlog.get_logger().info("ingest_started")
    out = capsys.readouterr().out
    record = json.loads(out.strip().splitlines()[-1])
    assert record["request_id"] == "run-1"
    assert "document_text" not in record and "user" not in record and "CANARY-TEXT" not in out


def test_an_explicit_request_id_wins_over_the_bound_one(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", fmt="json")
    with structlog.contextvars.bound_contextvars(request_id="bound"):
        structlog.get_logger().info("query_started", request_id="explicit")
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["request_id"] == "explicit"


def test_a_line_with_no_bound_request_id_gets_none(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", fmt="json")
    structlog.get_logger().info("anything")
    assert "request_id" not in json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_level_filters_debug(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", fmt="json")
    structlog.get_logger().debug("hidden")
    assert capsys.readouterr().out == ""
