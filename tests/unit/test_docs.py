"""M1.11: the README states the deployment requirements and the Decisions section is complete."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TECH = (REPO / "docs" / "TECH_STACK.md").read_text(encoding="utf-8")
DECISIONS = TECH.split("\n## Decisions\n", 1)[1].split("\n## ", 1)[0]


def decision(n: int) -> str:
    match = re.search(rf"^\*\*AD{n}: .+?(?=^\*\*AD{n + 1}: |\Z)", DECISIONS, re.M | re.S)
    assert match, f"AD{n} missing"
    return match.group(0)


def test_six_decisions_exist_in_order_with_why_and_consequences() -> None:
    assert re.findall(r"^\*\*AD(\d): ", DECISIONS, re.M) == ["1", "2", "3", "4", "5", "6"]
    for n in range(1, 7):
        text = decision(n)
        assert "*Alternatives:*" in text and "*Consequences:*" in text and len(text) > 400, n


def test_there_is_no_adr_folder_and_nothing_refers_to_one() -> None:
    assert not (REPO / "docs" / "adr").exists()
    tracked = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
    pattern = re.compile(r"\bADRs?\b|ADR-\d|docs/adr|/adr/|#adrs", re.I)
    offenders = []
    for name in tracked:
        path = REPO / name
        if not path.is_file() or path.suffix not in {".md", ".py", ".yaml", ".yml", ".toml", ".txt", ""}:
            continue
        if path == Path(__file__).resolve():
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if pattern.search(line):
                offenders.append(f"{name}:{number}")
    assert not offenders, offenders


def test_every_ad_reference_points_at_an_existing_decision() -> None:
    for name in ("README.md", "docs/PLAN.md", "docs/STATUS.md", "docs/PROCESS.md", "docs/TECH_STACK.md", "docs/AGENT.md"):
        text = (REPO / name).read_text(encoding="utf-8")
        for n in re.findall(r"\bAD(\d)\b", text):
            assert 1 <= int(n) <= 6, (name, n)
        for anchor in re.findall(r"TECH_STACK\.md#(decisions[a-z-]*)", text):
            assert anchor == "decisions", (name, anchor)


def test_ad1_records_the_node_timeout_rationale_on_the_locked_versions() -> None:
    text = decision(1)
    assert "S1b" in text and "S1c" in text and "1.3.6" in text and "did **not** reproduce" in text
    assert "depends on neither" in text


def test_ad5_states_the_guarantee_precisely() -> None:
    text = decision(5)
    assert "never sends text to a non-loopback endpoint" in text and "OLLAMA_NO_CLOUD" in text
    assert "no default provider" in text.lower() and "CONFIG_PROVIDER_NOT_SET" in text and "-cloud" in text


def test_s1b_is_recorded_as_not_reproduced_and_no_doc_asserts_the_stale_reason() -> None:
    """ARCH R1 M2: queue wait did NOT count against a node timeout on langgraph 1.3.6; the decision rests on S1c."""
    status = (REPO / "docs" / "STATUS.md").read_text(encoding="utf-8")
    assert "S1b" in status and "not reproduced" in status and "1.3.6" in status
    ledger = (REPO / "docs" / "TECH_STACK.md").read_text(encoding="utf-8")
    row = next(line for line in ledger.splitlines() if line.startswith("| S1b"))
    assert "not reproduced" in row and "NodeTimeoutError at 0.50 s |" not in row
    agent = (REPO / "docs" / "AGENT.md").read_text(encoding="utf-8")
    line = next(ln for ln in agent.splitlines() if ln.startswith("- **No node-level timeout"))
    assert "S1c" in line and "because queue wait counts" not in line
    assert "S1c" in decision(4)
    process = (REPO / "docs" / "PROCESS.md").read_text(encoding="utf-8")
    assert "No node `TimeoutPolicy` (S1b)" not in process
    recheck = (REPO / "tests" / "contract" / "test_library_recheck.py").read_text(encoding="utf-8")
    assert "recorded in docs/STATUS.md" in recheck  # the comment is now true because of the asserts above


def test_status_reflects_that_m1_is_implemented_with_the_unexecuted_gates() -> None:
    """PR2 review 8: the Milestone 1 row said 'not started ... no code exists' and Next steps said to start M1.0."""
    status = (REPO / "docs" / "STATUS.md").read_text(encoding="utf-8")
    row = next(line for line in status.splitlines() if line.startswith("| Milestone 1 |"))
    assert "not started" not in row and "no code exists" not in row
    assert "implemented" in row and "M1.0 to M1.13" in row
    for gate in ("offline-netns", "real local model server", "pip-audit"):
        assert gate in row, gate
    steps = status.split("## Next steps", 1)[1]
    assert "Start M1.0" not in steps and "start M1.0" not in steps
    assert "offline-netns" in steps and "local_stack_smoke" in steps and "ci/ci-workflow.yml.txt" not in steps
    assert "| Code built | **none** |" not in status and "this PR holds documents only" not in status


def test_status_records_the_first_github_run_and_the_waived_advisories() -> None:
    status = (REPO / "docs" / "STATUS.md").read_text(encoding="utf-8")
    gates = status.split("### Release gates", 1)[1].split("\n## ", 1)[0]
    assert "52626646148" in gates and "offline-netns" in gates and "passed" in gates
    assert "did not read" in gates and "continue-on-error" in gates  # the probe is a finding, not a gate
    assert "has not yet gone green" in gates and "Dependency audit" in gates
    assert "13 ignored" in gates and "Secret scan" in gates and "scripts/check_secret_scan.py" in gates
    secret = next(line for line in gates.splitlines() if "Secret scan" in line)
    assert "has not yet gone green" in secret and "unconfirmed" in secret and "file, line and type" in secret
    assert "has not been run" not in gates  # the old 'pip-audit has not been run' sentence is gone
    section = status.split("## Known limitations (M1)", 1)[1].split("\n### ", 1)[0]
    for needle in (
        "PYSEC-2026-311", "PYSEC-2026-3813", "PYSEC-2026-3814", "PYSEC-2026-3815", "chromadb", "PersistentClient",
        "PYSEC-2026-4403", "PYSEC-2026-4404", "PYSEC-2026-4405", "PYSEC-2026-4406", "orjson", "reachability",
        "pillow", "reportlab", "remove the waiver", "pip-audit",
    ):  # fmt: skip
        assert needle in section, needle
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "52626646148" in readme and "secret-scan step" in readme and "not yet gone" in readme


def test_known_limitations_and_release_gates_are_recorded() -> None:
    """ARCH R2: limitations the review left open are written down with what happens and the recommended fix."""
    status = (REPO / "docs" / "STATUS.md").read_text(encoding="utf-8")
    assert "## Known limitations (M1)" in status
    section = status.split("## Known limitations (M1)", 1)[1].split("\n## ", 1)[0]
    for needle in (
        "usage.llm_calls", "allowed_hosts", "RFC 5737", "HuggingFaceEmbeddings", "privacy.offline",
        "0.0.0.0", "api.allowed_hosts", "timeout_s", "synthesizer attempt", "offline-netns", "real local model server",
        "not been executed", "only accepted non-loopback Host", "loopback forms", "the QA reports are not part of this repository",
        "max_embedding_chars_per_run", "embedding server",
    ):  # fmt: skip
        assert needle in section, needle
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    known = readme.split("## Known limits (M1)", 1)[1]
    assert "Hub-side" in known and "empty index" in known and "docs/STATUS.md" in known
    tech = (REPO / "docs" / "TECH_STACK.md").read_text(encoding="utf-8")
    assert "Hub-side failures cannot be validated up front" in tech
    assert "abort before any write" in tech and "per-document failures" in tech
    assert "`details.max_bytes`" in tech
    assert "`CONFIG_INVALID`, `CONFIG_PROVIDER_NOT_SET` and `PRIVACY_VIOLATION` map to 400" in tech
    agent = (REPO / "docs" / "AGENT.md").read_text(encoding="utf-8")
    assert "so a soft-deadline synthesis always fits" not in agent
    assert "one synthesizer attempt" in agent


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
