"""An ingest run has a request id in the report, the CLI output, the logs and its trace (issue #15)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import structlog

from agentic_rag.ingestion.loaders.base import Source
from agentic_rag.observability.logging import configure_logging
from tests.api.test_api import client, make_app
from tests.cli.test_cli import CORPUS, rag, write_config
from tests.fake_server import FakeServer
from tests.integration.test_observability_graph import build


def log_events(stderr: str) -> list[dict[str, Any]]:
    events = []
    for line in stderr.splitlines():
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
    return events


def test_the_json_report_and_the_log_lines_carry_the_same_request_id(tmp_path: Path) -> None:
    with FakeServer() as server:
        result = rag(write_config(tmp_path, server.url), "ingest", str(CORPUS))
    assert result.exit_code == 0, result.stderr
    request_id = json.loads(result.stdout)["request_id"]
    assert len(request_id) == 12 and request_id[0] in "abcdef"  # never numeric-looking (#11)
    events = log_events(result.stderr)
    by_event = {e["event"]: e for e in events if e.get("request_id") == request_id}
    assert {"ingest_started", "ingest_finished", "document_ingested"} <= set(by_event)


def test_the_human_summary_prints_the_request_id(tmp_path: Path) -> None:
    with FakeServer() as server:
        result = rag(write_config(tmp_path, server.url), "ingest", str(CORPUS), json_mode=False)
    assert result.exit_code == 0
    line = result.stdout.strip().splitlines()[-1]
    assert "3 ingested" in line and "request_id=" in line


def test_a_partly_failed_ingest_names_the_run_in_its_failure_logs(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "good.txt").write_text("The kettle is on the second shelf of the pantry cupboard.\n" * 3)
    (inbox / "empty.txt").write_text("")
    with FakeServer() as server:
        result = rag(write_config(tmp_path, server.url), "ingest", str(inbox))
    assert result.exit_code == 3
    request_id = json.loads(result.stdout)["request_id"]
    failed = [e for e in log_events(result.stderr) if e["event"] == "document_failed"]
    assert failed and all(e["request_id"] == request_id for e in failed)


def test_two_runs_have_two_ids(tmp_path: Path) -> None:
    with FakeServer() as server:
        config = write_config(tmp_path, server.url)
        first = json.loads(rag(config, "ingest", str(CORPUS)).stdout)["request_id"]
        second = json.loads(rag(config, "ingest", str(CORPUS)).stdout)["request_id"]
    assert first != second


async def test_the_trace_root_has_the_same_id_and_is_a_warning_when_documents_failed(tmp_path: Path) -> None:
    app, backend, _ = build(tmp_path)
    inbox = tmp_path / "in"
    inbox.mkdir()
    (inbox / "good.txt").write_text("The kettle is on the second shelf of the pantry cupboard.\n" * 3)
    (inbox / "empty.txt").write_text("")
    report = await app.ingest([Source(kind="path", uri=str(inbox), path=inbox, trusted_root=inbox)])
    root = backend.span("rag.ingest")
    assert report.failures and root["attrs"]["request_id"] == report.request_id
    assert root["level"] == "WARNING" and root["status_message"] == "documents_failed" and root["error"] is False


async def test_an_ingest_log_line_carries_the_run_id_and_none_of_the_callers_other_context(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Review: with text logging off a document_text bound around the call appeared on every ingest log line."""
    app, _, _ = build(tmp_path)
    inbox = tmp_path / "in"
    inbox.mkdir()
    (inbox / "good.txt").write_text("The kettle is on the second shelf of the pantry cupboard.\n" * 3)
    configure_logging(level="INFO", fmt="json")
    with structlog.contextvars.bound_contextvars(document_text="CANARY-DOCUMENT-TEXT"):
        report = await app.ingest([Source(kind="path", uri=str(inbox), path=inbox, trusted_root=inbox)])
    out = capsys.readouterr().out
    events = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    assert {"ingest_started", "ingest_finished"} <= {e["event"] for e in events}
    assert all(e["request_id"] == report.request_id and "document_text" not in e for e in events)
    assert "CANARY-DOCUMENT-TEXT" not in out


async def test_a_retry_during_an_ingest_carries_the_run_id(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    app, _, _ = build(tmp_path)
    inbox = tmp_path / "in"
    inbox.mkdir()
    (inbox / "good.txt").write_text("The kettle is on the second shelf of the pantry cupboard.\n" * 3)
    app.embeddings.fail.append(ConnectionError("blip"))  # type: ignore[attr-defined]
    configure_logging(level="INFO", fmt="json")
    report = await app.ingest([Source(kind="path", uri=str(inbox), path=inbox, trusted_root=inbox)])
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    [retry] = [e for e in events if e["event"] == "retry_scheduled"]
    assert retry["request_id"] == report.request_id and report.documents_ingested == 1


async def test_a_clean_ingest_keeps_the_default_level(tmp_path: Path) -> None:
    app, backend, _ = build(tmp_path)
    inbox = tmp_path / "in"
    inbox.mkdir()
    (inbox / "good.txt").write_text("The kettle is on the second shelf of the pantry cupboard.\n" * 3)
    report = await app.ingest([Source(kind="path", uri=str(inbox), path=inbox, trusted_root=inbox)])
    assert not report.failures and backend.span("rag.ingest").get("level") is None


async def test_the_http_response_carries_the_request_id(tmp_path: Path) -> None:
    app, _, _ = make_app(tmp_path)
    (tmp_path / "inbox" / "note.txt").write_text("The kettle is on the second shelf of the pantry cupboard.\n" * 3)
    async with client(app) as c:
        response = await c.post("/ingest", json={})
    assert response.status_code == 200 and len(response.json()["request_id"]) == 12
