"""The CI secret-scan gate: a finding prints file, line and type (never the value) and fails; no finding passes."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_secret_scan.py"
HASH = "0123456789abcdef0123456789abcdef01234567"  # pragma: allowlist secret
VALUE = "ghs_ThisIsTheSecretValueThatMustNeverBePrinted"  # pragma: allowlist secret


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_secret_scan", SCRIPT)
    assert spec and spec.loader, "scripts/check_secret_scan.py must exist"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scan_with_findings() -> dict[str, object]:
    return {
        "version": "1.5.0",
        "results": {
            "b/file.py": [
                {"type": "Secret Keyword", "filename": "b/file.py", "hashed_secret": HASH, "is_verified": False, "line_number": 7, "secret": VALUE},
            ],
            ".git/config": [
                {"type": "Base64 High Entropy String", "filename": ".git/config", "hashed_secret": HASH, "line_number": 12},
                {"type": "Hex High Entropy String", "filename": ".git/config", "hashed_secret": HASH, "line_number": 3},
            ],
        },
    }


def test_findings_are_listed_by_file_line_and_type_sorted_and_fail() -> None:
    code, text = load().report(scan_with_findings())
    assert code == 1
    lines = text.splitlines()
    assert lines[0].startswith("Secret scan: 3 finding(s) in 2 file(s)")
    assert lines[1:] == [
        ".git/config:3: Hex High Entropy String",
        ".git/config:12: Base64 High Entropy String",
        "b/file.py:7: Secret Keyword",
    ]


def test_the_report_never_contains_a_secret_value_or_hash() -> None:
    _, text = load().report(scan_with_findings())
    assert VALUE not in text and HASH not in text and "hashed_secret" not in text and "secret\"" not in text


def test_no_findings_passes_quietly() -> None:
    code, text = load().report({"version": "1.5.0", "results": {}})
    assert code == 0 and "no findings" in text.lower()


def test_malformed_scan_output_fails_loudly_instead_of_passing() -> None:
    for bad in ({}, {"results": []}, {"results": {"f": "oops"}}, {"results": {"f": [{"type": "X"}]}}):
        code, text = load().report(bad)
        assert code == 2 and "unexpected" in text.lower(), bad


def run_script(tmp_path: Path, payload: str) -> subprocess.CompletedProcess[str]:
    scan = tmp_path / "scan.json"
    scan.write_text(payload, encoding="utf-8")
    return subprocess.run([sys.executable, str(SCRIPT), str(scan)], capture_output=True, text=True, check=False)


def test_script_exit_codes_and_output_stream(tmp_path: Path) -> None:
    clean = run_script(tmp_path, json.dumps({"results": {}}))
    assert clean.returncode == 0
    dirty = run_script(tmp_path, json.dumps(scan_with_findings()))
    assert dirty.returncode == 1 and ".git/config:12: Base64 High Entropy String" in dirty.stdout
    assert VALUE not in dirty.stdout + dirty.stderr and HASH not in dirty.stdout + dirty.stderr
    broken = run_script(tmp_path, "not json")
    assert broken.returncode == 2 and "Traceback" not in broken.stderr
    missing = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path / "nope.json")], capture_output=True, text=True)
    assert missing.returncode == 2 and "Traceback" not in missing.stderr
