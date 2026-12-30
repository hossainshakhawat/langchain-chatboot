"""The export-stage filter checks the structural attributes too (model name, usage, level, type).

The module docstring of ``langfuse_backend`` promises that any attribute without an allow-listed, valid value is
deleted before a batch leaves the process. Model name, usage details, level and type used to be kept whatever their
value, so a caller that bypassed the facade (the SDK client used directly) could send text in them.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("langfuse")
pytest.importorskip("opentelemetry.proto.collector.trace.v1.trace_service_pb2")

from agentic_rag.observability.langfuse_backend import export_filter  # noqa: E402
from tests.fake_langfuse import fake_langfuse  # noqa: E402
from tests.unit.test_langfuse_backend import CANARY, attrs_of, spans_of, telemetry  # noqa: E402

PREFIX = "langfuse.observation."


@pytest.fixture(autouse=True)
def fresh_sdk() -> Iterator[None]:
    yield
    from langfuse._client.resource_manager import LangfuseResourceManager

    LangfuseResourceManager.reset()


def dropped(attributes: dict[str, Any], *, capture: bool = False) -> set[str]:
    params = SimpleNamespace(spans={"s": SimpleNamespace(attributes=attributes)})
    result = export_filter(capture)(params=params)
    patch = result.span_patches.get("s")
    return set(patch.delete_attributes) if patch else set()


# ------------------------------------------------------------------ the filter, value by value


@pytest.mark.parametrize("model", ["llama3.1:8b", "qwen2.5:7b-instruct", "nomic-embed-text"])
def test_a_model_name_with_the_shape_of_a_name_is_kept(model: str) -> None:
    assert dropped({f"{PREFIX}model.name": model}) == set()


@pytest.mark.parametrize("model", [f"m {CANARY} with spaces", "x" * 200, "", "a\nb", "a b"])
def test_a_model_name_that_is_not_a_name_is_deleted(model: str) -> None:
    assert dropped({f"{PREFIX}model.name": model}) == {f"{PREFIX}model.name"}


def test_usage_details_with_only_input_and_output_counts_are_kept() -> None:
    assert dropped({f"{PREFIX}usage_details": json.dumps({"input": 11, "output": 7})}) == set()
    assert dropped({f"{PREFIX}usage_details": json.dumps({"input": 11})}) == set()


@pytest.mark.parametrize(
    "usage",
    [
        {"input": 1, CANARY: 2},
        {"input": 1, "total": 2},
        {"input": "5"},
        {"input": -1},
        {"input": True},
        {"input": 1.5},
        [1, 2],
        "not a mapping",
    ],
)
def test_usage_details_with_other_keys_or_values_are_deleted(usage: Any) -> None:
    assert dropped({f"{PREFIX}usage_details": json.dumps(usage)}) == {f"{PREFIX}usage_details"}


def test_usage_details_that_is_not_json_is_deleted() -> None:
    assert dropped({f"{PREFIX}usage_details": f"{{{CANARY}"}) == {f"{PREFIX}usage_details"}


@pytest.mark.parametrize("level", ["DEBUG", "DEFAULT", "WARNING", "ERROR"])
def test_the_sdk_levels_are_kept(level: str) -> None:
    assert dropped({f"{PREFIX}level": level}) == set()


@pytest.mark.parametrize("level", [f"ERROR {CANARY}", "error", "", 3])
def test_any_other_level_is_deleted(level: Any) -> None:
    assert dropped({f"{PREFIX}level": level}) == {f"{PREFIX}level"}


@pytest.mark.parametrize("kind", ["span", "generation", "embedding", "retriever"])
def test_the_observation_types_the_facade_uses_are_kept(kind: str) -> None:
    assert dropped({f"{PREFIX}type": kind}) == set()


@pytest.mark.parametrize("kind", [f"generation {CANARY}", "Generation", "", "agent", 3])
def test_any_other_type_is_deleted(kind: Any) -> None:
    assert dropped({f"{PREFIX}type": kind}) == {f"{PREFIX}type"}


# ------------------------------------------------------------------ the real SDK, bypassing the facade


def test_hostile_model_and_usage_set_on_the_sdk_client_never_reach_the_server_but_valid_ones_do() -> None:
    with fake_langfuse() as server:
        tel = telemetry(server.url, capture=False)
        client = tel._backend._client  # the SDK client behind the adapter (test-only access)
        with client.start_as_current_observation(
            name="rogue", as_type="generation", model=f"m {CANARY} and more",
            usage_details={"input": 5, "output": 3, f"k{CANARY}": 1},
        ):  # fmt: skip
            pass
        with client.start_as_current_observation(
            name="fine", as_type="generation", model="llama3.1:8b", usage_details={"input": 5, "output": 3},
        ):  # fmt: skip
            pass
        tel.flush()
        assert server.wait_for(1)
        tel.shutdown()
        assert CANARY.encode() not in server.body_bytes()
        spans = {s.name: attrs_of(s) for s in spans_of(server)}
        assert f"{PREFIX}model.name" not in spans["rogue"] and f"{PREFIX}usage_details" not in spans["rogue"]
        assert spans["fine"][f"{PREFIX}model.name"] == "llama3.1:8b"
        assert json.loads(spans["fine"][f"{PREFIX}usage_details"]) == {"input": 5, "output": 3}
