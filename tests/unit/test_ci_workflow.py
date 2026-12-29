"""M1.13 workflow shape: the offline-netns job and the gates PROCESS names."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Shipped as ci/ci-workflow.yml.txt because the push token lacked the `workflow` scope;
# copy it to .github/workflows/ci.yml to enable it.
_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = _ROOT / "ci" / "ci-workflow.yml.txt"
if not WORKFLOW.exists():
    WORKFLOW = _ROOT / ".github" / "workflows" / "ci.yml"


def load() -> dict[str, Any]:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def steps_text(job: dict[str, Any]) -> str:
    return "\n".join(str(s.get("run", "")) + str(s.get("uses", "")) for s in job["steps"])


def test_workflow_triggers_and_never_publishes() -> None:
    wf = load()
    triggers = wf.get("on") or wf.get(True)  # YAML 1.1 parses a bare `on` as True
    assert set(triggers) == {"push", "pull_request"}
    text = WORKFLOW.read_text(encoding="utf-8").lower()
    for forbidden in ("secrets.", "pypi", "docker push", "twine", "deploy"):
        assert forbidden not in text, forbidden
    assert wf["permissions"] == {"contents": "read"}


def test_quality_job_runs_the_documented_gates_on_both_pythons() -> None:
    job = load()["jobs"]["test"]
    assert job["strategy"]["matrix"]["python-version"] == ["3.11", "3.12"]
    text = steps_text(job)
    for needle in ("ruff check", "mypy", 'pytest -m "not live"', "--cov-fail-under=85", "pip-audit", "detect-secrets"):
        assert needle in text, needle
    assert "--extra api" in text and "--extra ollama" in text and "--extra openai-compatible" in text
    assert "--frozen" in text


def test_offline_netns_job_runs_the_suite_without_a_network() -> None:
    job = load()["jobs"]["offline-netns"]
    text = steps_text(job)
    assert "unshare -rn" in text and 'pytest -m "not live"' in text and "NETNS_JOB=1" in text
    assert "ip link set lo up" in text, "loopback must be up inside the namespace"
    assert "continue-on-error" not in job and all(
        not s.get("continue-on-error") or "probe" in s.get("name", "").lower() for s in job["steps"]
    )


def test_offline_netns_job_has_a_telemetry_probe_that_cannot_fail_the_build() -> None:
    probe = [s for s in load()["jobs"]["offline-netns"]["steps"] if "probe" in s.get("name", "").lower()]
    assert len(probe) == 1 and probe[0]["continue-on-error"] is True
    run = probe[0]["run"]
    assert "ANONYMIZED_TELEMETRY" in run and "HF_HUB_DISABLE_TELEMETRY" in run and "unshare -rn" in run


def test_every_action_is_pinned_to_a_major_version_or_sha() -> None:
    for job in load()["jobs"].values():
        for step in job["steps"]:
            if "uses" in step:
                assert "@" in step["uses"] and not step["uses"].endswith("@main"), step["uses"]
