"""Graph assembly (ADR-001). No node ``timeout=``: per-step timeouts live inside the nodes."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agentic_rag.graph.deps import GraphDeps
from agentic_rag.graph.nodes.aggregate import make_aggregate
from agentic_rag.graph.nodes.dispatcher import make_dispatcher
from agentic_rag.graph.nodes.retrieval_agent import make_retrieval_agent
from agentic_rag.graph.nodes.synthesizer import make_synthesizer
from agentic_rag.graph.state import AgentTaskInput, RagInput, RagOutput, RagState
from agentic_rag.runtime import RunContext

__all__ = ["GraphDeps", "build_graph"]


def make_router(deps: GraphDeps):
    cfg = deps.cfg

    def route_after_plan(state: RagState) -> list[Send]:
        top_k = state.get("top_k") or cfg.retrieval.top_k
        filters = {**cfg.retrieval.filter, **(state.get("filters") or {})} or None
        return [
            Send(
                "retrieval_agent",
                AgentTaskInput(task=task, request_id=state["request_id"], filters=filters, top_k=top_k),
            )
            for task in state["plan"]
        ]

    return route_after_plan


def build_graph(deps: GraphDeps) -> Any:
    graph = StateGraph(RagState, context_schema=RunContext, input_schema=RagInput, output_schema=RagOutput)
    graph.add_node("dispatcher", make_dispatcher(deps))
    graph.add_node("retrieval_agent", make_retrieval_agent(deps), input_schema=AgentTaskInput)
    graph.add_node("aggregate", make_aggregate(deps))
    graph.add_node("synthesizer", make_synthesizer(deps))
    graph.add_edge(START, "dispatcher")
    graph.add_conditional_edges("dispatcher", make_router(deps), ["retrieval_agent"])
    graph.add_edge("retrieval_agent", "aggregate")
    graph.add_edge("aggregate", "synthesizer")
    graph.add_edge("synthesizer", END)
    return graph.compile()
