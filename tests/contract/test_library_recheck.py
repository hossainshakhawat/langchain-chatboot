"""Library re-check gate (PLAN M1.0 gate; run before M1.7 and again before M1.10).

S1a: ``max_concurrency`` throttles ``Send`` fan-out (observed, not documented: RK2).
S1b: a node ``TimeoutPolicy`` is a real wall-clock bound for a running node (the ledger's original claim that queue
wait also counts did not reproduce; see the FINDING below and docs/STATUS.md).
S1c: a raising ``Send`` branch fails the whole ``ainvoke`` (so agents must return failure results).

FINDING (recorded in docs/STATUS.md): the spike in TECH_STACK says queue wait counts against a node
timeout (NodeTimeoutError at 0.50 s with N=1 and four 0.3 s tasks). On the locked langgraph 1.3.6 / Python 3.12.16
that did NOT reproduce: the same graph finished in 1.21 s with no error. The design does not depend on either
behaviour because ``build_graph`` sets no node timeout (ADR-001), so these tests assert only what we rely on.
"""

from __future__ import annotations

import asyncio
import operator
from typing import Annotated, Any, TypedDict

import pytest
from langgraph.errors import NodeTimeoutError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, TimeoutPolicy


class State(TypedDict, total=False):
    n: int
    results: Annotated[list[int], operator.add]


def build(peak: list[int], *, sleep: float = 0.05, timeout: TimeoutPolicy | None = None, boom_at: int | None = None):  # type: ignore[no-untyped-def]
    current = 0

    async def fan(state: State) -> dict[str, Any]:
        return {}

    def route(state: State) -> list[Send]:
        return [Send("w", {"i": i}) for i in range(state["n"])]

    async def worker(state: dict[str, int]) -> dict[str, Any]:
        nonlocal current
        current += 1
        peak.append(current)
        await asyncio.sleep(sleep)
        current -= 1
        if state["i"] == boom_at:
            raise RuntimeError("worker crashed")
        return {"results": [state["i"]]}

    graph = StateGraph(State)
    graph.add_node("fan", fan)
    if timeout is None:
        graph.add_node("w", worker)
    else:
        graph.add_node("w", worker, timeout=timeout)
    graph.add_edge(START, "fan")
    graph.add_conditional_edges("fan", route, ["w"])
    graph.add_edge("w", END)
    return graph.compile()


@pytest.mark.parametrize(("cap", "expected_peak"), [(1, 1), (2, 2), (4, 4), (8, 8), (None, 8)])
async def test_s1a_max_concurrency_throttles_send_fan_out(cap: int | None, expected_peak: int) -> None:
    peak: list[int] = []
    out = await build(peak).ainvoke({"n": 8}, {"max_concurrency": cap} if cap else {})
    assert max(peak) == expected_peak
    assert sorted(out["results"]) == list(range(8))


async def test_s1b_node_timeout_policy_bounds_a_running_node() -> None:
    with pytest.raises(NodeTimeoutError):
        await build([], sleep=1.0, timeout=TimeoutPolicy(run_timeout=0.2)).ainvoke({"n": 1}, {"max_concurrency": 1})


async def test_s1c_a_raising_send_branch_fails_the_whole_invoke() -> None:
    with pytest.raises(RuntimeError, match="worker crashed"):
        await build([], boom_at=1).ainvoke({"n": 3})
