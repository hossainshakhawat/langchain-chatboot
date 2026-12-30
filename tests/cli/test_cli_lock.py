"""M1.12: ``rag ingest`` and ``rag query`` refuse while ``rag serve`` holds the data_dir lock."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from agentic_rag.cli import app
from agentic_rag.store.lock import ServeLock
from tests.fakes import config_dict

CORPUS = Path(__file__).resolve().parents[1] / "fixtures" / "corpus"


def test_ingest_holds_the_exclusive_lock_for_its_whole_run_and_releases_it_on_every_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR2 review 6: ingest only checked the lock, so `rag serve` or a second ingest could start mid-run."""
    from agentic_rag import cli
    from agentic_rag.errors import RagError
    from agentic_rag.store.lock import check_not_locked
    from agentic_rag.types import IngestReport

    data_dir = tmp_path / "data"
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(config_dict(app={"data_dir": str(data_dir)})))
    runner = CliRunner()
    seen: dict[str, object] = {}
    mode: dict[str, str | None] = {"fail": None}

    class StubApp:
        def close(self) -> None:
            return None

        async def ingest(self, *args: object, **kwargs: object) -> IngestReport:
            for name, attempt in (
                ("check", lambda: check_not_locked(data_dir)),  # what `rag query` does
                ("second_ingest", lambda: ServeLock(data_dir).acquire()),  # what `rag serve` / another ingest does
            ):
                try:
                    attempt()
                    seen[name] = "NOT BLOCKED"
                except RagError as error:
                    seen[name] = error.code
            if mode["fail"] == "error":
                raise RagError("EMBEDDING_MISMATCH", "boom")
            if mode["fail"] == "crash":
                raise RuntimeError("unexpected")
            return IngestReport()

    monkeypatch.setattr(cli.RagApp, "build", staticmethod(lambda cfg, **kw: StubApp()))
    for fail, expected_exit in ((None, 0), ("error", 4), ("crash", 1)):
        mode["fail"] = fail
        seen.clear()
        result = runner.invoke(app, ["--config", str(config), "--json", "ingest", str(CORPUS)])
        assert result.exit_code == expected_exit, (fail, result.output)
        assert seen == {"check": "DATA_DIR_LOCKED", "second_ingest": "DATA_DIR_LOCKED"}, fail
        check_not_locked(data_dir)  # released on success, on a RagError and on a crash
        with ServeLock(data_dir):
            pass
    assert oct(data_dir.stat().st_mode & 0o777) == "0o700"


def test_cli_refuses_while_serve_lock_held(tmp_path: Path) -> None:
    data = config_dict(app={"data_dir": str(tmp_path / "data")})
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(data))
    runner = CliRunner()
    with ServeLock(tmp_path / "data"):
        for args in (["ingest", str(CORPUS)], ["query", "anything?"]):
            result = runner.invoke(app, ["--config", str(config), "--json", *args])
            assert result.exit_code == 4, (args, result.stderr)
            assert json.loads(result.stderr.strip().splitlines()[-1])["error"]["code"] == "DATA_DIR_LOCKED"
    # released: the same command now gets past the lock check (and fails later on the unreachable model server)
    after = runner.invoke(app, ["--config", str(config), "--json", "query", "anything?"])
    assert "DATA_DIR_LOCKED" not in after.stderr
