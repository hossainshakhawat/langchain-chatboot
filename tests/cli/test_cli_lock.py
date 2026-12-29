"""M1.12: ``rag ingest`` and ``rag query`` refuse while ``rag serve`` holds the data_dir lock."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from agentic_rag.cli import app
from agentic_rag.store.lock import ServeLock
from tests.fakes import config_dict

CORPUS = Path(__file__).resolve().parents[1] / "fixtures" / "corpus"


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
