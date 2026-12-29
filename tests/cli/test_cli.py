"""M1.8: CLI ``ingest`` and ``config`` (exit codes 2 and 3). Real Typer, real Chroma, real Ollama client against a fake server."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from agentic_rag.cli import app, build_sources
from agentic_rag.errors import RagError
from tests.fake_server import FakeServer
from tests.fakes import config_dict, merge

REPO = Path(__file__).resolve().parents[2]
CORPUS = REPO / "tests" / "fixtures" / "corpus"
runner = CliRunner()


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


def err(result: Any) -> dict[str, Any]:
    """The error shape is the last line of stderr (log lines may precede it)."""
    return json.loads(result.stderr.strip().splitlines()[-1])["error"]  # type: ignore[no-any-return]


def rag(config: Path, *args: str, json_mode: bool = True) -> Any:
    argv = ["--config", str(config), *(["--json"] if json_mode else []), *args]
    return runner.invoke(app, argv)


def embed_calls(server: FakeServer) -> int:
    return server.requests.count("/api/embed")


def test_cli_nul_byte_path_is_a_clean_usage_error(tmp_path: Path) -> None:
    """QA B1 (CLI side): Typer itself rejects an embedded NUL (exit 2, usage error, no traceback); the library guard covers the rest.

    The wording of the NUL message comes from the interpreter ('embedded null byte' on 3.11, 'embedded null character'
    on 3.12), so only the behaviour is asserted.
    """
    with FakeServer() as server:
        config = write_config(tmp_path, server.url)
        result = rag(config, "ingest", "a\x00b")
    assert result.exit_code == 2
    assert "Traceback" not in result.output and "Usage:" in result.stderr and "paths" in result.stderr
    assert result.exception is None or isinstance(result.exception, SystemExit)
    with pytest.raises(RagError) as info:  # a library caller that bypasses Typer gets the typed error
        build_sources([Path("a\x00b")], hf=None)
    assert info.value.code == "INVALID_REQUEST"


def test_cli_reset_with_unknown_loader_keeps_the_index(tmp_path: Path) -> None:
    """ARCH R3 M1: `--loader nope --reset` exits non-zero with the standard error and the index is unchanged."""
    with FakeServer() as server:
        config = write_config(tmp_path, server.url)
        assert rag(config, "ingest", str(CORPUS)).exit_code == 0
        embedded = embed_calls(server)
        result = rag(config, "ingest", str(CORPUS), "--loader", "nope", "--reset")
        assert result.exit_code == 2 and err(result)["code"] == "INVALID_REQUEST"
        assert "nope" in err(result)["message"]
        again = rag(config, "ingest", str(CORPUS))
        assert again.exit_code == 0 and json.loads(again.stdout)["documents_skipped"] == 3
        assert embed_calls(server) == embedded


def test_cli_reset_with_invalid_hf_options_keeps_the_index(tmp_path: Path) -> None:
    """ARCH R2 M1 via the CLI flags: --hf-split and --hf-limit 0 are rejected before --reset wipes anything."""
    with FakeServer() as server:
        config = write_config(tmp_path, server.url)
        assert rag(config, "ingest", str(CORPUS)).exit_code == 0
        embedded = embed_calls(server)
        for flags in (["--hf-split", "bad split"], ["--hf-limit", "0"], ["--hf-text-field", ""], ["--hf-text-field", " "]):
            result = rag(config, "ingest", "--reset", "--hf", "org/name", *flags)
            assert result.exit_code == 2 and err(result)["code"] == "CONFIG_INVALID", flags
        again = rag(config, "ingest", str(CORPUS))
        assert again.exit_code == 0 and json.loads(again.stdout)["documents_skipped"] == 3
        assert embed_calls(server) == embedded, "the index survived: nothing needed re-embedding"


def test_ingest_corpus_then_reingest_makes_zero_embedding_calls(tmp_path: Path) -> None:
    with FakeServer() as server:
        config = write_config(tmp_path, server.url)
        first = rag(config, "ingest", str(CORPUS), "--chunk-size", "500", "--chunk-overlap", "50")
        assert first.exit_code == 0, first.stderr
        report = json.loads(first.stdout)
        assert report["documents_ingested"] == 3 and report["failures"] == [] and report["chunks_upserted"] > 3
        calls = embed_calls(server)
        assert calls >= 1
        second = rag(config, "ingest", str(CORPUS), "--chunk-size", "500", "--chunk-overlap", "50")
        assert second.exit_code == 0, second.stderr
        again = json.loads(second.stdout)
        assert again["documents_skipped"] == 3 and again["chunks_upserted"] == 0 and again["chunks_deleted"] == 0
        assert embed_calls(server) == calls


def test_human_output_is_a_short_summary_on_stdout(tmp_path: Path) -> None:
    with FakeServer() as server:
        result = rag(write_config(tmp_path, server.url), "ingest", str(CORPUS), json_mode=False)
    assert result.exit_code == 0
    assert "3 ingested" in result.stdout and "0 failed" in result.stdout


def test_logs_never_pollute_stdout(tmp_path: Path) -> None:
    with FakeServer() as server:
        result = rag(write_config(tmp_path, server.url), "ingest", str(CORPUS))
    json.loads(result.stdout)  # stdout is exactly one JSON document


def test_cli_named_path_outside_allowed_roots_ingests(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "note.md").write_text("# Note\n\nA named path is trusted even though it is outside allowed_roots.\n")
    with FakeServer() as server:
        result = rag(write_config(tmp_path, server.url), "ingest", str(elsewhere))
    assert result.exit_code == 0 and json.loads(result.stdout)["documents_ingested"] == 1


def test_no_path_ingests_allowed_roots(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "a.txt").write_text("a document in the inbox that has comfortably more than fifty characters.")
    with FakeServer() as server:
        result = rag(write_config(tmp_path, server.url), "ingest")
    assert result.exit_code == 0 and json.loads(result.stdout)["documents_ingested"] == 1


def test_exit_2_when_provider_is_not_set_and_error_shape_goes_to_stderr(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"version": 1}))
    result = rag(path, "ingest", str(CORPUS))
    assert result.exit_code == 2
    error = err(result)
    assert error["code"] == "CONFIG_PROVIDER_NOT_SET" and "supported" in error["details"]
    assert result.stdout == ""


def test_exit_2_for_privacy_violation_and_missing_path_and_overlap(tmp_path: Path) -> None:
    remote = tmp_path / "remote.yaml"
    remote.write_text(yaml.safe_dump(config_dict(models={"chat": {"base_url": "http://8.8.8.8:11434"}})))
    result = rag(remote, "ingest", str(CORPUS))
    assert result.exit_code == 2 and err(result)["code"] == "PRIVACY_VIOLATION"
    with FakeServer() as server:
        config = write_config(tmp_path, server.url)
        missing = rag(config, "ingest", str(tmp_path / "ghost"))
        assert missing.exit_code == 2 and err(missing)["code"] == "NOT_FOUND"
        (tmp_path / "data").mkdir(exist_ok=True)
        overlap = rag(config, "ingest", str(tmp_path / "data"))
        assert overlap.exit_code == 2 and err(overlap)["code"] == "PATH_NOT_ALLOWED"
        bad = rag(config, "ingest", str(CORPUS), "--chunk-size", "500", "--chunk-overlap", "400")
        assert bad.exit_code == 2 and err(bad)["details"]["field"] == "chunking.chunk_overlap"


def test_exit_3_when_the_run_finishes_with_failures(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "good.txt").write_text("a good document with comfortably more than fifty characters of text in it.")
    (inbox / "empty.txt").write_bytes(b"")
    with FakeServer() as server:
        result = rag(write_config(tmp_path, server.url), "ingest", str(inbox))
    report = json.loads(result.stdout)
    assert result.exit_code == 3 and report["documents_ingested"] == 1
    assert [f["error"]["code"] for f in report["failures"]] == ["EMPTY_DOCUMENT"]


def test_unreachable_model_server_gives_typed_failures_and_exit_3(tmp_path: Path) -> None:
    with FakeServer() as server:
        url = server.url  # the port is closed again after the block: connection refused
    result = rag(write_config(tmp_path, url), "ingest", str(CORPUS))
    report = json.loads(result.stdout)
    assert result.exit_code == 3 and report["documents_ingested"] == 0
    assert {f["error"]["code"] for f in report["failures"]} == {"UPSTREAM_MODEL_ERROR"}


def test_exit_4_on_embedding_mismatch_and_reset_recovers(tmp_path: Path) -> None:
    with FakeServer() as server:
        assert rag(write_config(tmp_path, server.url), "ingest", str(CORPUS)).exit_code == 0
        other = write_config(
            tmp_path, server.url, models={"embeddings": {"provider": "ollama", "model": "another-embedding-model"}}
        )
        clash = rag(other, "ingest", str(CORPUS))
        assert clash.exit_code == 4 and err(clash)["code"] == "EMBEDDING_MISMATCH"
        fixed = rag(other, "ingest", str(CORPUS), "--reset")
        assert fixed.exit_code == 0 and json.loads(fixed.stdout)["documents_ingested"] == 3


def test_loader_flag_forces_a_loader(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "notes.dat").write_text("plain words in an unknown extension that is long enough to be kept.")
    with FakeServer() as server:
        config = write_config(tmp_path, server.url)
        assert rag(config, "ingest", str(inbox)).exit_code == 3  # UNSUPPORTED_FORMAT without the flag
        assert rag(config, "ingest", str(inbox), "--loader", "text").exit_code == 0


def test_config_show_prints_effective_config_without_secrets(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("SOME_PLACEHOLDER_KEY", "never-printed-value")
    config = write_config(tmp_path, "http://127.0.0.1:11434")
    result = rag(config, "config", "show")
    assert result.exit_code == 0 and "never-printed-value" not in result.stdout
    shown = json.loads(result.stdout)
    assert shown["models"]["chat"]["provider"] == "ollama" and shown["agents"]["max_concurrent_agents"] == 4


def test_config_validate_ok_and_warning_and_failure(tmp_path: Path) -> None:
    config = write_config(tmp_path, "http://127.0.0.1:11434")
    ok = rag(config, "config", "validate")
    assert ok.exit_code == 0 and json.loads(ok.stdout) == {"ok": True, "warnings": []}
    slow = write_config(tmp_path, "http://127.0.0.1:11434", agents={"agent_max_attempts": 4})
    warned = rag(slow, "config", "validate")
    assert warned.exit_code == 0 and "other queries" in json.loads(warned.stdout)["warnings"][0]
    broken = write_config(tmp_path, "http://127.0.0.1:11434", limits={"soft_deadline_s": 400})
    assert rag(broken, "config", "validate").exit_code == 2


def test_example_config_fails_validation_as_shipped() -> None:
    result = runner.invoke(app, ["--config", str(REPO / "config" / "config.example.yaml"), "--json", "config", "validate"])
    assert result.exit_code == 2 and err(result)["code"] == "CONFIG_PROVIDER_NOT_SET"


# ---------------------------------------------------------------- argument handling (pure)


def test_build_sources_for_paths_trusts_the_named_directory(tmp_path: Path) -> None:
    file = tmp_path / "a.txt"
    file.write_text("x")
    sources = build_sources([tmp_path, file], hf=None, loader="text")
    assert [s.trusted_root for s in sources] == [tmp_path.resolve(), tmp_path.resolve()]
    assert all(s.kind == "path" and s.loader == "text" for s in sources)


def test_build_sources_for_hugging_face_maps_flags_to_options() -> None:
    (source,) = build_sources(
        [], hf="org/name", hf_split="validation", hf_config="cfg", hf_revision="abc", hf_text_fields=["context"], hf_limit=200
    )
    assert source.kind == "huggingface" and source.uri == "org/name"
    assert source.options == {
        "split": "validation", "config_name": "cfg", "revision": "abc", "text_fields": ["context"], "max_rows": 200
    }  # fmt: skip


def test_build_sources_omits_unset_hf_options() -> None:
    (source,) = build_sources([], hf="org/name")
    assert source.options == {}
