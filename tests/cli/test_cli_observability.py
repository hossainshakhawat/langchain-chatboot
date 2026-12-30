"""O5: `rag query`, `rag ingest`, `rag config validate` with Langfuse enabled, against a fake loopback Langfuse and a
fake local model server. The whole stack runs: Typer, Chroma, LangGraph, the Langfuse SDK. Only the servers are fakes."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

pytest.importorskip("langfuse")

from agentic_rag.cli import app  # noqa: E402
from agentic_rag.types import QueryResult  # noqa: E402
from tests.fake_langfuse import FakeLangfuse, fake_langfuse  # noqa: E402
from tests.fake_server import FakeServer, chat_responder  # noqa: E402
from tests.fakes import config_dict, merge  # noqa: E402
from tests.unit.test_langfuse_backend import attrs_of, spans_of  # noqa: E402

CORPUS = Path(__file__).resolve().parents[1] / "fixtures" / "corpus"
CANARY = "CANARYtext-ZZZ-9q"
PK = "pk-lf-test-0123456789"  # pragma: allowlist secret
SK = "sk-lf-test-fedcba9876"  # pragma: allowlist secret
runner = CliRunner()


def reply(payload: dict[str, Any]) -> str:
    if payload.get("format"):
        return json.dumps({"sub_questions": ["main bearing temperature limit", "pressure alarm threshold"]})
    prompt = payload["messages"][-1]["content"]
    return f"The bearing must stay below 70 degrees {CANARY} [1][2]." if '<source n="1"' in prompt else "No."


@pytest.fixture(autouse=True)
def keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", PK)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", SK)
    for var in ("LANGFUSE_HOST", "LANGFUSE_BASE_URL", "LANGFUSE_MEDIA_UPLOAD_ENABLED", "LANGFUSE_TRACING_ENABLED"):
        monkeypatch.delenv(var, raising=False)


def write_config(tmp_path: Path, model_url: str, langfuse: dict[str, Any] | None, **overrides: Any) -> Path:
    data = merge(
        config_dict(
            app={"data_dir": str(tmp_path / "data")},
            ingest={"allowed_roots": [str(tmp_path / "inbox")]},
            agents={"retry_initial_backoff_s": 0.01, "retry_max_backoff_s": 0.01},
        ),
        overrides,
    )
    data["models"]["chat"]["base_url"] = model_url
    data["models"]["embeddings"]["base_url"] = model_url
    if langfuse is not None:
        data["observability"] = {"langfuse": {"enabled": True, "flush_timeout_s": 5, **langfuse}}
    path = tmp_path / "config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data))
    return path


def rag(config: Path, *args: str) -> Any:
    return runner.invoke(app, ["--config", str(config), "--json", *args])


def paths_and_names(server: FakeLangfuse) -> tuple[set[str], set[str]]:
    return set(server.paths()), {s.name for s in spans_of(server)}


@pytest.fixture(autouse=True)
def fresh_sdk() -> Any:
    yield
    from langfuse._client.resource_manager import LangfuseResourceManager

    LangfuseResourceManager.reset()


def test_query_and_ingest_send_one_metadata_only_trace_each_and_the_output_is_unchanged(tmp_path: Path) -> None:
    with FakeServer(chat_responder(reply)) as model, fake_langfuse() as lf:
        plain = write_config(tmp_path / "plain", model.url, None)
        watched = write_config(tmp_path / "watched", model.url, {"host": lf.url})
        for config in (plain, watched):
            ingested = rag(config, "ingest", str(CORPUS), "--chunk-size", "500", "--chunk-overlap", "50")
            assert ingested.exit_code == 0, ingested.stderr
        question = f"How hot may the main bearing get? {CANARY}"
        off = QueryResult.model_validate_json(rag(plain, "query", question).stdout)
        result = rag(watched, "query", question)
        on = QueryResult.model_validate_json(result.stdout)
    assert result.exit_code == 0, result.stderr
    assert (off.status, off.answer, off.usage, [c.n for c in off.citations]) == (
        on.status, on.answer, on.usage, [c.n for c in on.citations]
    )  # fmt: skip
    paths, names = paths_and_names(lf)
    assert paths == {"POST /api/public/otel/v1/traces"}
    assert {"rag.ingest", "rag.query", "retrieval_agent", "synthesizer", "llm.synthesizer", "embed"} <= names
    assert CANARY.encode() not in lf.body_bytes(), "question, document and answer text never leave in metadata mode"
    assert b"pump_station_guide" not in lf.body_bytes() and str(tmp_path).encode() not in lf.body_bytes()
    root = next(s for s in spans_of(lf) if s.name == "rag.query")
    assert attrs_of(root)["langfuse.observation.metadata.request_id"] == on.request_id
    assert not any(k.endswith((".input", ".output")) for s in spans_of(lf) for k in attrs_of(s))


def test_capture_content_true_sends_the_question_and_answer_to_the_loopback_server(tmp_path: Path) -> None:
    with FakeServer(chat_responder(reply)) as model, fake_langfuse() as lf:
        config = write_config(tmp_path, model.url, {"host": lf.url, "capture_content": True})
        assert rag(config, "ingest", str(CORPUS), "--chunk-size", "500", "--chunk-overlap", "50").exit_code == 0
        assert rag(config, "query", f"How hot may the main bearing get? {CANARY}").exit_code == 0
    assert CANARY.encode() in lf.body_bytes()


def test_an_unreachable_langfuse_server_changes_neither_the_result_nor_the_exit_code(tmp_path: Path) -> None:
    dead = FakeLangfuse().start()
    url = dead.url
    dead.stop()
    with FakeServer(chat_responder(reply)) as model:
        config = write_config(tmp_path, model.url, {"host": url, "export_timeout_s": 1, "flush_timeout_s": 2})
        assert rag(config, "ingest", str(CORPUS), "--chunk-size", "500", "--chunk-overlap", "50").exit_code == 0
        result = rag(config, "query", "How hot may the main bearing get?")
    assert result.exit_code == 0, result.stderr
    assert QueryResult.model_validate_json(result.stdout).status == "answered"


def test_a_slow_langfuse_server_does_not_hold_the_command_for_long(tmp_path: Path) -> None:
    import time

    with FakeServer(chat_responder(reply)) as model, fake_langfuse() as lf:
        lf.delay_s = 8.0
        config = write_config(tmp_path, model.url, {"host": lf.url, "export_timeout_s": 1, "flush_timeout_s": 1})
        assert rag(config, "ingest", str(CORPUS), "--chunk-size", "500", "--chunk-overlap", "50").exit_code == 0
        started = time.monotonic()
        result = rag(config, "query", "How hot may the main bearing get?")
        elapsed = time.monotonic() - started
    assert result.exit_code == 0 and elapsed < 6.0


# ------------------------------------------------------------------ startup validation: config errors only


@pytest.mark.parametrize(
    ("langfuse", "code"),
    [
        ({"host": "https://cloud.langfuse.com"}, "PRIVACY_VIOLATION"),
        ({"host": "http://10.1.2.3:3000"}, "PRIVACY_VIOLATION"),
        ({"host": None}, "CONFIG_INVALID"),
        ({"host": "http://127.0.0.1:3000", "sample_rate": 2}, "CONFIG_INVALID"),
    ],
)
def test_config_validate_rejects_bad_hosts_and_values_with_exit_2(tmp_path: Path, langfuse: dict[str, Any], code: str) -> None:
    config = write_config(tmp_path, "http://127.0.0.1:11434", langfuse)
    result = rag(config, "config", "validate")
    assert result.exit_code == 2, result.stderr
    assert json.loads(result.stderr.strip().splitlines()[-1])["error"]["code"] == code


def test_config_validate_rejects_missing_keys_without_echoing_any_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LANGFUSE_SECRET_KEY")
    config = write_config(tmp_path, "http://127.0.0.1:11434", {"host": "http://127.0.0.1:3000"})
    result = rag(config, "config", "validate")
    assert result.exit_code == 2 and SK not in result.stderr and PK not in result.stderr
    assert json.loads(result.stderr.strip().splitlines()[-1])["error"]["details"]["field"] == (
        "observability.langfuse.secret_key_env"
    )


def test_config_validate_does_not_contact_the_langfuse_server(tmp_path: Path) -> None:
    with fake_langfuse() as lf:
        config = write_config(tmp_path, "http://127.0.0.1:11434", {"host": lf.url})
        assert rag(config, "config", "validate").exit_code == 0
        assert rag(config, "config", "show").exit_code == 0
    assert lf.requests == []


def test_config_show_prints_the_key_variable_names_and_never_their_values(tmp_path: Path) -> None:
    config = write_config(tmp_path, "http://127.0.0.1:11434", {"host": "http://127.0.0.1:3000"})
    shown = rag(config, "config", "show").stdout
    assert "LANGFUSE_PUBLIC_KEY" in shown and PK not in shown and SK not in shown


def test_enabled_without_the_sdk_installed_is_a_config_error_with_the_install_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "agentic_rag.observability.langfuse_backend", None)  # an import now fails
    config = write_config(tmp_path, "http://127.0.0.1:11434", {"host": "http://127.0.0.1:3000"})
    result = rag(config, "query", "anything?")
    assert result.exit_code == 2, result.stderr
    error = json.loads(result.stderr.strip().splitlines()[-1])["error"]
    assert error["code"] == "CONFIG_INVALID" and "uv sync --inexact --extra observability" in error["message"]
