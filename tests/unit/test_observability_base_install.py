"""The base install (no `observability` extra) never imports the Langfuse SDK and says what to install.

Runs everywhere: in the test job after a re-sync without the extra (`BASE_INSTALL_CHECK=1`, where the SDK must be
absent) and in the `offline-netns` job, which never installs it. With the extra installed it still proves that
importing the application and building the no-op telemetry does not import the SDK.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agentic_rag.errors import RagError
from agentic_rag.observability.factory import build_telemetry
from tests.fakes import make_config

REPO = Path(__file__).resolve().parents[2]
SDK_PRESENT = importlib.util.find_spec("langfuse") is not None


def test_the_sdk_is_absent_in_the_base_install_check() -> None:
    if os.environ.get("BASE_INSTALL_CHECK") != "1":
        pytest.skip("only asserted by the CI step that re-syncs without the extra")
    assert not SDK_PRESENT, "the base install must not contain langfuse"


def test_importing_the_application_with_monitoring_off_imports_no_langfuse_module() -> None:
    probe = REPO / "tests" / "helpers_langfuse_import_probe.py"
    out = subprocess.run(  # noqa: S603
        [sys.executable, str(probe)],
        capture_output=True,
        text=True,
        cwd=REPO,
        check=True,
        env={"PYTHONPATH": f"{REPO}:{REPO / 'src'}", "PATH": "/usr/bin:/bin"},
    )
    assert out.stdout.strip() == "CLEAN", out.stdout + out.stderr


@pytest.mark.skipif(SDK_PRESENT, reason="the SDK is installed")
def test_enabled_monitoring_without_the_sdk_is_a_config_error_naming_the_extra() -> None:
    cfg = make_config(observability={"langfuse": {"enabled": True, "host": "http://127.0.0.1:3000"}})
    keys = {"LANGFUSE_PUBLIC_KEY": "pk-lf-test-0123456789", "LANGFUSE_SECRET_KEY": "sk-lf-test-fedcba9876"}  # pragma: allowlist secret
    with pytest.raises(RagError) as info:
        build_telemetry(cfg, keys)
    assert info.value.code == "CONFIG_INVALID" and "uv sync --inexact --extra observability" in info.value.message


def test_a_disabled_config_needs_no_sdk_at_all() -> None:
    assert build_telemetry(make_config(), {}).enabled is False
