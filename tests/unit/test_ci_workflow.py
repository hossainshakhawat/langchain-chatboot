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


def secret_scan_run() -> str:
    return str(next(s["run"] for s in load()["jobs"]["test"]["steps"] if "detect-secrets" in str(s.get("run", ""))))


def secret_scan_pattern() -> str:
    run = secret_scan_run()
    assert "--all-files" in run and "--exclude-files" in run
    return run.split("--exclude-files", 1)[1].split("'")[1]


def test_secret_scan_excludes_only_git_internals_the_lockfile_venv_and_tool_caches() -> None:
    import re

    pattern = secret_scan_pattern()
    assert pattern == r"(^|/)\.git/|uv\.lock|\.venv|\.(mypy|ruff|pytest)_cache", "no blanket exclude of src/tests/docs"
    # detect-secrets applies the regex with re.search to the relative path: .git/ is excluded, lookalikes are not
    for excluded in (".git/config", "sub/.git/config", ".git/hooks/pre-commit.sample", "uv.lock", ".venv/x.py"):
        assert re.search(pattern, excluded), excluded
    for scanned in (".github/workflows/ci.yml", "docs/.github/x.md", "src/agentic_rag/.gitignore", ".gitignore",
                    "src/gitutils/.git_notes.py", "docs/STATUS.md", "tests/unit/test_config.py"):  # fmt: skip
        assert not re.search(pattern, scanned), scanned


def test_secret_scan_failure_is_diagnosable_and_still_a_gate() -> None:
    run = secret_scan_run()
    assert "python3 -c" not in run and "python -c" not in run  # no silent inline exit-code check
    assert "scripts/check_secret_scan.py" in run and "/tmp/scan.json" in run
    assert "||" not in run and "continue-on-error" not in str(
        next(s for s in load()["jobs"]["test"]["steps"] if "detect-secrets" in str(s.get("run", "")))
    ), "the step must stay a real gate"
    assert (Path(__file__).resolve().parents[2] / "scripts" / "check_secret_scan.py").exists()


WAIVED = {
    "PYSEC-2026-311", "PYSEC-2026-3813", "PYSEC-2026-3814", "PYSEC-2026-3815",  # chromadb server advisories
    "PYSEC-2026-4403", "PYSEC-2026-4404", "PYSEC-2026-4405", "PYSEC-2026-4406",  # orjson (transitive of chromadb)
}  # fmt: skip


def audit_step() -> str:
    steps = [s for s in load()["jobs"]["test"]["steps"] if "pip-audit" in str(s.get("run", ""))]
    assert len(steps) == 1, "exactly one audit step"
    return str(steps[0]["run"])


def test_audit_checks_the_runtime_lockfile_not_the_project_or_dev_group() -> None:
    run = audit_step()
    assert "uv export" in run and "--frozen" in run and "--no-dev" in run and "--no-emit-project" in run
    assert "--extra api" in run and "--extra ollama" in run and "--extra openai-compatible" in run
    assert "-r " in run and "--no-deps" in run and "--disable-pip" in run
    assert "--skip-editable" not in run  # the project itself is not in the exported file


def test_audit_waivers_are_exactly_the_documented_ids_each_with_a_reason() -> None:
    run = audit_step()
    ignore_lines = [line for line in run.splitlines() if "--ignore-vuln" in line]
    ids = [line.split("--ignore-vuln", 1)[1].split()[0] for line in ignore_lines]
    assert sorted(ids) == sorted(WAIVED), "waive exactly the eight reviewed advisories, nothing else"
    for line in ignore_lines:
        reason = line.split("#", 1)[1].strip() if "#" in line else ""
        assert len(reason) >= 15, f"every waiver needs a reason on the same line: {line!r}"
    assert "--ignore-vuln\n" not in run and "--ignore-vuln " in run
    assert "PYSEC" not in run.replace("--ignore-vuln PYSEC", "")  # no other ids, no blanket ignore


def test_the_test_job_installs_the_observability_extra_and_the_audit_covers_it() -> None:
    job = load()["jobs"]["test"]
    syncs = [s["run"] for s in job["steps"] if "uv sync" in str(s.get("run", ""))]
    assert syncs and "--extra observability" in syncs[0], "the tests that use the SDK must run in CI"
    assert "--extra observability" in audit_step(), "what ships with the extra is audited too"
    assert "--cov-fail-under=85" in steps_text(job)


def test_a_base_install_step_proves_the_sdk_is_absent_and_nothing_imports_it() -> None:
    job = load()["jobs"]["test"]
    names = [s.get("name", "") for s in job["steps"]]
    (index,) = [i for i, n in enumerate(names) if "base install" in n.lower()]
    step = job["steps"][index]
    run = str(step["run"])
    assert "uv sync --frozen" in run and "--extra observability" not in run, "re-sync WITHOUT the extra"
    assert "BASE_INSTALL_CHECK=1" in run and "tests/unit/test_observability_base_install.py" in run
    tests_index = next(i for i, s in enumerate(job["steps"]) if "--cov-fail-under=85" in str(s.get("run", "")))
    assert index > tests_index, "it must run after the main tests, which need the extra"
    assert not step.get("continue-on-error")


def test_the_offline_job_never_installs_the_observability_extra() -> None:
    job = load()["jobs"]["offline-netns"]
    text = steps_text(job)
    assert "observability" not in text and "langfuse" not in text.lower()
    assert "uv sync --frozen" in text and "--offline" in text
