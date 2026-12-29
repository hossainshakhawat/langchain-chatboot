# ADR-0004: Thin vertical slice first; degrade gracefully instead of discarding work

## Status
Accepted (M1.10).

## Context
A first milestone must be shippable. Local models are slow and unreliable, so deadlines will fire often.

## Decision
M1 ships ingest, a dispatcher, one agent type and a synthesizer, with no rewrite loop. Every heavier feature has a build
trigger (PLAN: Milestones). A soft deadline (`limits.soft_deadline_s`) stops starting work and synthesizes from the
evidence collected (`deadline_hit=soft`, `degraded`). The hard deadline (`limits.request_timeout_s`), a failing
synthesizer, and a budget hit in the synthesizer return an **extractive fallback** built from `RunContext.progress`, a
plain list that survives graph cancellation; it makes no model call. With no evidence the original error is raised.
Programming errors (`INTERNAL`) are never masked.

## Alternatives
- A LangGraph checkpointer: persistence for one list.
- Per-node timeouts: rejected because a raising branch fails the whole query (S1c); see ADR-0001 for the S1b amendment.

## Consequences
`QueryResult` carries `answer_mode` (`llm` or `extractive`) and `deadline_hit` (`none`, `soft`, `hard`); there is no
`soft_deadline_hit` field and `rounds` is 0. Extractive text is excerpts, not an answer, and slow local models use it
more (RK10). The synthesizer's own timeout is `min(role timeout, hard remaining - 1)`; with under a second left the
outer hard deadline decides.
