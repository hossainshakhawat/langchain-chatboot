"""M5: what the adapter relies on that is not public API, and the pin that keeps it honest.

The adapter reaches into ``LangfuseResourceManager._instances`` (the SDK's one-client-per-public-key registry) so a
second client never silently reuses the first one's host. If a newer SDK renames it, the ``try`` in the adapter would
only log a warning and the host-reuse bug would come back unnoticed: so this fails in CI instead, and the version
range is one minor release wide so an upgrade is a deliberate change that has to pass these tests first.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def test_the_sdk_still_has_the_singleton_registry_the_adapter_resets() -> None:
    pytest.importorskip("langfuse")
    from langfuse._client.resource_manager import LangfuseResourceManager

    registry = getattr(LangfuseResourceManager, "_instances", None)
    assert isinstance(registry, dict), (
        "langfuse no longer has LangfuseResourceManager._instances as a dict: the adapter's host-reuse protection "
        "(_forget_existing_client, ledger row L7) no longer works; change the adapter and the pin together"
    )
    assert callable(getattr(LangfuseResourceManager, "reset", None)), "the tests' cleanup uses LangfuseResourceManager.reset"


def test_the_pin_is_one_minor_release_wide_and_the_lock_file_agrees() -> None:
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    (spec,) = [s for s in project["project"]["optional-dependencies"]["observability"] if s.startswith("langfuse")]
    match = re.fullmatch(r"langfuse>=(\d+)\.(\d+),<(\d+)\.(\d+)", spec)
    assert match, spec
    low_major, low_minor, high_major, high_minor = map(int, match.groups())
    assert (high_major, high_minor) == (low_major, low_minor + 1), f"{spec} allows more than one minor release"
    lock = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8"))
    (locked,) = [p for p in lock["package"] if p["name"] == "langfuse"]
    major, minor, *_ = (int(x) for x in locked["version"].split("."))
    assert (major, minor) == (low_major, low_minor), f"uv.lock has langfuse {locked['version']}, pyproject says {spec}"
