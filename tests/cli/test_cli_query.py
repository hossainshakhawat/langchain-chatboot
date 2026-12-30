"""M1.11: ``rag query`` (exit codes 0 and 4). Real Typer, Chroma, LangGraph, ChatOllama and OllamaEmbeddings against a
fake local model server, so the whole stack runs except the model itself."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from agentic_rag.cli import app, parse_filters
from agentic_rag.errors import RagError
from agentic_rag.types import QueryResult
from tests.fake_server import FakeServer, chat_responder
from tests.fakes import config_dict, merge

CORPUS = Path(__file__).resolve().parents[1] / "fixtures" / "corpus"
runner = CliRunner()


def reply(payload: dict[str, Any]) -> str:
    if payload.get("format"):  # structured output request from the dispatcher
        return json.dumps({"sub_questions": ["main bearing temperature limit", "pressure alarm threshold"]})
    prompt = payload["messages"][-1]["content"]
    return "The bearing must stay below 70 degrees and the alarm is 42 units [1][2]." if '<source n="1"' in prompt else "No."


def write_config(tmp_path: Path, url: str, **overrides: Any) -> Path:
    data = merge(
        config_dict(
            app={"data_dir": str(tmp_path / "data")},
            ingest={"allowed_roots": [str(tmp_path / "inbox")]},
            agents={"retry_initial_backoff_s": 0.01, "retry_max_backoff_s": 0.01},
        ),
        overrides,
    )
    data["models"]["chat"]["base_url"] = url
    data["models"]["embeddings"]["base_url"] = url
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def rag(config: Path, *args: str, json_mode: bool = True) -> Any:
    return runner.invoke(app, ["--config", str(config), *(["--json"] if json_mode else []), *args])


def err(result: Any) -> dict[str, Any]:
    return json.loads(result.stderr.strip().splitlines()[-1])["error"]  # type: ignore[no-any-return]


def ingest(config: Path) -> None:
    result = rag(config, "ingest", str(CORPUS), "--chunk-size", "500", "--chunk-overlap", "50")
    assert result.exit_code == 0, result.stderr


def test_query_json_validates_against_query_result_and_citations_resolve(tmp_path: Path) -> None:
    with FakeServer(chat_responder(reply)) as server:
        config = write_config(tmp_path, server.url)
        ingest(config)
        result = rag(config, "query", "How hot may the main bearing get?")
    assert result.exit_code == 0, result.stderr
    parsed = QueryResult.model_validate_json(result.stdout)
    assert parsed.status == "answered" and parsed.answer_mode == "llm" and parsed.rounds == 0
    assert parsed.citations and parsed.usage.llm_calls >= 3 and parsed.usage.output_tokens > 0
    import chromadb

    collection = chromadb.PersistentClient(path=str(tmp_path / "data" / "chroma")).get_collection(
        "default", embedding_function=None  # type: ignore[arg-type]
    )
    stored = set(collection.get(ids=[c.chunk_id for c in parsed.citations], include=[])["ids"])
    assert stored == {c.chunk_id for c in parsed.citations}


def test_query_human_output_is_the_answer_then_numbered_sources(tmp_path: Path) -> None:
    with FakeServer(chat_responder(reply)) as server:
        config = write_config(tmp_path, server.url)
        ingest(config)
        result = rag(config, "query", "How hot may the main bearing get?", json_mode=False)
    assert result.exit_code == 0
    answer, _, sources = result.stdout.partition("Sources:")
    assert "70 degrees" in answer and sources.strip().startswith("[1] file://")


def test_query_trace_flag_fills_the_trace(tmp_path: Path) -> None:
    with FakeServer(chat_responder(reply)) as server:
        config = write_config(tmp_path, server.url)
        ingest(config)
        traced = json.loads(rag(config, "query", "pump alarm threshold", "--trace").stdout)
        plain = json.loads(rag(config, "query", "pump alarm threshold").stdout)
    assert len(traced["trace"]) == 2 and plain["trace"] is None


def test_query_with_a_chat_server_that_fails_returns_the_extractive_fallback_with_exit_0(tmp_path: Path) -> None:
    with FakeServer(chat_responder(reply, fail_chat=503)) as server:
        config = write_config(tmp_path, server.url, dispatcher={"strategy": "passthrough"})
        ingest(config)
        result = rag(config, "query", "How hot may the main bearing get?")
    assert result.exit_code == 0, result.stderr
    parsed = QueryResult.model_validate_json(result.stdout)
    assert parsed.status == "extractive_fallback" and parsed.answer_mode == "extractive" and parsed.degraded
    assert parsed.answer.startswith("[1]") and parsed.citations


def test_query_exit_4_when_the_embedding_server_is_unreachable(tmp_path: Path) -> None:
    with FakeServer(chat_responder(reply)) as server:
        config = write_config(tmp_path, server.url)
        ingest(config)
    result = rag(config, "query", "How hot may the main bearing get?")  # the server is gone now
    assert result.exit_code == 4
    assert err(result)["code"] == "ALL_AGENTS_FAILED"


def test_query_exit_2_for_invalid_requests(tmp_path: Path) -> None:
    with FakeServer(chat_responder(reply)) as server:
        config = write_config(tmp_path, server.url)
        for args in (["query", "  "], ["query", "ok?", "--filter", "novalue"], ["query", "ok?", "--filter", "title=x"],
                     ["query", "ok?", "--top-k", "0"]):  # fmt: skip
            result = rag(config, *args)
            assert result.exit_code == 2, args
            assert err(result)["code"] == "INVALID_REQUEST"


def test_empty_index_abstains_with_exit_0(tmp_path: Path) -> None:
    with FakeServer(chat_responder(reply)) as server:
        result = rag(write_config(tmp_path, server.url), "query", "Anything at all?")
    parsed = QueryResult.model_validate_json(result.stdout)
    assert result.exit_code == 0 and parsed.status == "insufficient_evidence" and parsed.citations == []


def test_query_options_reach_the_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class StubApp:
        def close(self) -> None:
            return None

        async def query(self, question: str, **kwargs: Any) -> QueryResult:
            seen.update(question=question, **kwargs)
            return QueryResult(request_id="r", status="insufficient_evidence", answer="none")

    monkeypatch.setattr("agentic_rag.cli.RagApp.build", lambda cfg, **kw: StubApp())
    with FakeServer() as server:
        config = write_config(tmp_path, server.url)
        result = rag(config, "query", "the question", "--max-agents", "3", "--top-k", "7",
                     "--filter", "loader=text", "--filter", "source_kind=path", "--trace")  # fmt: skip
    assert result.exit_code == 0, result.stderr
    assert seen == {"question": "the question", "max_agents": 3, "top_k": 7,
                    "filters": {"loader": "text", "source_kind": "path"}, "include_trace": True}  # fmt: skip


def test_parse_filters() -> None:
    assert parse_filters(["a=b", "c=d=e"]) == {"a": "b", "c": "d=e"}
    assert parse_filters([]) is None
    for bad in (["novalue"], ["=x"], ["k="]):
        with pytest.raises(RagError) as info:
            parse_filters(bad)
        assert info.value.code == "INVALID_REQUEST"
