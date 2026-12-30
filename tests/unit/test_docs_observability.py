"""The observability docs say what the code does: the field table is the allow-list, the names are real tests."""

from __future__ import annotations

import re
from pathlib import Path

from agentic_rag.observability import METADATA_FIELDS

REPO = Path(__file__).resolve().parents[2]
README = (REPO / "README.md").read_text(encoding="utf-8")
TECH = (REPO / "docs" / "TECH_STACK.md").read_text(encoding="utf-8")
STATUS = (REPO / "docs" / "STATUS.md").read_text(encoding="utf-8")
PROCESS = (REPO / "docs" / "PROCESS.md").read_text(encoding="utf-8")
AGENT = (REPO / "docs" / "AGENT.md").read_text(encoding="utf-8")


def section(text: str, heading: str) -> str:
    start = text.index(heading)
    rest = text[start + len(heading) :]
    match = re.search(r"^## ", rest, re.M)
    return rest[: match.start()] if match else rest


def flat(text: str) -> str:
    """Whitespace collapsed, so a phrase wrapped over two lines still matches."""
    return re.sub(r"\s+", " ", text)


def test_the_readme_field_table_is_exactly_the_allow_list() -> None:
    body = section(README, "## Observability")
    rows = re.findall(r"^\| `([a-z_<>A-Z]+)` \| ([a-z]+) \| .+ \|$", body, re.M)
    documented = {name: shape for name, shape in rows}
    expected = dict(METADATA_FIELDS) | {"failures_<CODE>": "count"}
    assert documented == expected, (set(documented) ^ set(expected), {k for k in expected if documented.get(k) != expected[k]})


def test_the_readme_says_what_is_never_sent_how_to_run_langfuse_and_what_is_not_verified() -> None:
    body = flat(section(README, "## Observability"))
    for needle in (
        "uv sync --inexact --extra observability", "docker compose up -d", "127.0.0.1:3000:3000", "capture_content",
        "LANGFUSE_PUBLIC_KEY", "never", "question", "document text", "file path", "PRIVACY_VIOLATION",
        "/health", "has not been run against a real Langfuse server", "RAG_LIVE_LANGFUSE",
    ):  # fmt: skip
        assert needle in body, needle
    assert "pk-lf-" not in body and "sk-lf-" not in body, "no key shapes in the docs"


def test_tech_stack_records_the_guard_rule_the_telemetry_row_the_health_field_and_the_sdk_findings() -> None:
    guard = section(TECH, "## Privacy guard")
    assert "kind=observability" in guard and "check_observability" in guard and "LANGSMITH_TRACING_V2" in guard
    telemetry = section(TECH, "## Telemetry and offline")
    assert "Langfuse" in telemetry and "LANGFUSE_HOST" in telemetry
    assert '"observability"' in TECH.split("| `GET /health`", 1)[1].split("\n", 1)[0]
    assert "`observability`" in TECH.split("`PRIVACY_VIOLATION` (`details.kind`:", 1)[1].split(")", 1)[0]
    verified = TECH.split("### Verified behaviours", 1)[1].split("### Ledger", 1)[0]
    for row in ("L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9", "L10", "L12", "L13", "L14"):
        assert f"| {row}" in verified, row
    assert "not verified" in verified.lower() or "not run" in verified.lower()


def test_status_and_agent_describe_the_feature_and_its_open_gates() -> None:
    assert "Langfuse" in STATUS and "has not been run against a real Langfuse server" in flat(STATUS)
    assert "5.4.0" in STATUS
    assert "Telemetry" in AGENT and "rag.query" in AGENT and "llm.synthesizer" in AGENT


def test_the_process_doc_lists_observability_tests_and_every_name_exists() -> None:
    body = section(PROCESS, "## Observability testing rules")
    names = re.findall(r"`(test_[a-z0-9_]+)`", body)
    assert len(names) >= 12
    sources = "\n".join(p.read_text(encoding="utf-8") for p in (REPO / "tests").rglob("test_*.py"))
    missing = [n for n in names if not re.search(rf"def {n}\(", sources)]
    assert not missing, missing


def test_the_recipe_names_the_server_side_requirements_and_nothing_is_called_unread() -> None:
    body = flat(section(README, "## Observability"))
    for needle in (
        "TELEMETRY_ENABLED=false", "AUTH_DISABLE_SIGNUP=true", "eu.posthog.com", "https://langfuse.com/api/latest-releases",
        "docker.langfuse.com", "default-deny egress rule", "cannot see or control what the Langfuse **server** sends",
        "https://langfuse.com/self-hosting/security/telemetry", "OLLAMA_NO_CLOUD=1",
    ):  # fmt: skip
        assert needle in body, needle
    ad6 = TECH.split("**AD6:", 1)[1].split("## References", 1)[0]
    for needle in ("TELEMETRY_ENABLED=false", "AUTH_DISABLE_SIGNUP=true", "default-deny egress rule", "eu.posthog.com"):
        assert needle in ad6, needle
    for name, text in (("README", README), ("TECH_STACK", TECH), ("STATUS", STATUS)):
        assert "unread" not in text.lower(), f"{name} still says the server page was unread"
    assert "startup with exit code 2" in body and "an unreachable or failing server never does" in body


def test_the_readme_states_the_exit_loss_the_validate_limit_the_otlp_variables_and_the_shared_process_limit() -> None:
    body = flat(section(README, "## Observability"))
    for needle in (
        "A slow but working server costs spans at exit", "abandoned and lost", "counted in `spans_dropped`",
        "does not check that the SDK is installed", "uv sync --inexact --extra observability",
        "every `OTEL_EXPORTER_OTLP_*` and `OTEL_EXPORTER_OTLP_TRACES_*` variable",
    ):  # fmt: skip
        assert needle in body, needle
    assert "other Langfuse or OpenTelemetry clients" in flat(README)
    assert "OTEL_EXPORTER_*" not in README + TECH + flat(PROCESS), "the wrong claim about 'OTEL_EXPORTER_*' is gone"
    assert "Langfuse exit timing outliers" in STATUS


def test_no_doc_uses_the_word_stacked_for_this_feature() -> None:
    for name, text in (("README", README), ("TECH_STACK", TECH), ("STATUS", STATUS), ("PROCESS", PROCESS)):
        assert "stacked" not in text.lower(), name


def test_no_install_hint_for_the_extra_removes_the_other_extras() -> None:
    """``uv sync`` is exact: ``uv sync --extra observability`` alone uninstalls fastapi, ollama and the rest."""
    files = {
        "README.md": README,
        "docs/TECH_STACK.md": TECH,
        "config/config.example.yaml": (REPO / "config" / "config.example.yaml").read_text(encoding="utf-8"),
        "observability/factory.py": (REPO / "src/agentic_rag/observability/factory.py").read_text(encoding="utf-8"),
    }
    for name, text in files.items():
        assert "uv sync --extra observability" not in text, f"{name}: say `uv sync --inexact --extra observability`"
        assert "uv sync --inexact --extra observability" in text, name
