# ADR-0001: Bounded StateGraph with Send fan-out; max_concurrency as the per-query cap

## Status
Accepted (M1.10). Amended after the M1.7 library re-check: see Consequences.

## Context
A question must fan out to N concurrent retrieval agents per query, with failures isolated and outcomes visible in
traces. The model-facing stages read untrusted document text, so they must not control the flow.

## Decision
A LangGraph `StateGraph` with `dispatcher -> Send x M -> retrieval_agent -> aggregate -> synthesizer`. Workers append
to a reduced `agent_results`. The per-query cap is the `max_concurrency` run option, set to
`min(request max_agents, agents.max_concurrent_agents)`. Agents have no tools. Each step (embed, search) has its own
`asyncio.timeout`, retries run inside the node (`run_with_policy`), there is **no node-level `timeout=`** and no
checkpointer. A worker never raises (budget and cancellation excepted), because a raising branch fails the whole
`ainvoke` (S1c).

## Alternatives
- One node with `asyncio.gather`: hides the agents from traces and from LangGraph's own throttling.
- A tool-calling supervisor: the model controls the flow, which enlarges the prompt-injection surface.
- LangGraph `RetryPolicy`: kept `run_with_policy` instead because tests need an injectable clock and crashes must
  become results.

## Consequences
- `max_concurrency` throttling of `Send` fan-out is observed, not documented (S1a; peaks 1, 2, 4, 8 for those caps).
  `peak_concurrency_never_exceeds_n` guards it; a per-query semaphore is the fallback if it ever stops holding.
- **S1b finding.** The spike in TECH_STACK says a node `TimeoutPolicy` counts queue wait (`NodeTimeoutError` at 0.50 s
  with N=1 and four 0.3 s tasks). On the locked langgraph 1.3.6 and Python 3.12.16 this did **not** reproduce: the same
  graph finished in 1.21 s with no error, while a single task that really ran longer than the policy still raised.
  The design does not depend on either behaviour, because the graph sets no node timeout; the contract test asserts only
  that a running node is bounded. Re-run `tests/contract/test_library_recheck.py` on every upgrade of langgraph.
- Cancelling queued `Send` branches at the hard deadline makes langgraph 1.3.6 emit a `coroutine 'arun_with_retry' was
  never awaited` RuntimeWarning; it is filtered in `pyproject.toml` and is harmless.
- `recursion_limit` is 10 (R = 0).
