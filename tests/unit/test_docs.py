"""M1.11: the README states the deployment requirements and the ADRs are complete."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
ADRS = sorted((REPO / "docs" / "adr").glob("[0-9][0-9][0-9][0-9]-*.md"))
SECTIONS = ("Status", "Context", "Decision", "Alternatives", "Consequences")


def test_five_adrs_exist_in_order() -> None:
    assert [p.name[:4] for p in ADRS] == ["0001", "0002", "0003", "0004", "0005"]


@pytest.mark.parametrize("path", ADRS, ids=lambda p: p.name)
def test_adr_has_every_section_with_content(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert text.startswith(f"# ADR-{path.name[:4]}"), path.name
    for section in SECTIONS:
        body = re.search(rf"^## {section}\n(.+?)(?=^## |\Z)", text, re.M | re.S)
        assert body and len(body.group(1).strip()) >= 8, f"{path.name}: empty or missing '## {section}'"


def test_adr_one_records_the_s1b_finding_on_the_locked_versions() -> None:
    text = (REPO / "docs" / "adr" / "0001-bounded-stategraph-with-send-fan-out.md").read_text(encoding="utf-8")
    assert "S1b" in text and "1.3.6" in text and "does not depend" in text


def test_adr_five_states_the_guarantee_precisely() -> None:
    text = next(p for p in ADRS if p.name.startswith("0005")).read_text(encoding="utf-8")
    assert "never sends text to a non-loopback endpoint" in text and "OLLAMA_NO_CLOUD" in text


def test_readme_states_the_deployment_requirements() -> None:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    for needle in (
        "OLLAMA_NO_CLOUD=1",
        "default-deny",
        "cleartext",
        "one `rag serve` per `data_dir`",
        "CONFIG_PROVIDER_NOT_SET",
        "uv sync",
        "rag ingest",
        "rag query",
        "no default provider",
    ):
        assert needle in readme, needle


def test_readme_quick_start_commands_exist_in_the_cli() -> None:
    from typer.testing import CliRunner

    from agentic_rag.cli import app

    readme = (REPO / "README.md").read_text(encoding="utf-8")
    runner = CliRunner()
    for command in re.findall(r"^\s*(?:uv run )?rag ((?:ingest|query|config \w+|serve)\b)", readme, re.M):
        result = runner.invoke(app, [*command.split(), "--help"])
        assert result.exit_code == 0, command


def test_example_config_documents_every_top_level_section() -> None:
    from agentic_rag.config.schema import AppConfig

    text = (REPO / "config" / "config.example.yaml").read_text(encoding="utf-8")
    for key in AppConfig.model_fields:
        assert re.search(rf"^{key}:", text, re.M), f"config.example.yaml lacks the '{key}' section"


def test_example_config_does_not_enable_offline_mode() -> None:
    """privacy.offline: true would break first-time Hugging Face ingestion."""
    text = (REPO / "config" / "config.example.yaml").read_text(encoding="utf-8")
    assert re.search(r"^\s*offline:\s*false\b", text, re.M)
