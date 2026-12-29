"""S1e: how many super-steps does the plan's graph topology take, and what is the minimum
recursion_limit that completes for R = 1, 2, 5 rewrite rounds?

Topology (stub nodes, M=3 Send tasks per round):
  START -> dispatcher -> [retrieval_agent x M] -> aggregate -> grader -> (rewriter -> [retrieval_agent x M] -> aggregate -> grader)* -> synthesizer -> END
The grader says "insufficient" until R rewrites were made, so the loop runs the maximum number of rounds.
Expected by the plan (section 4.3): minimum completing limit is 4R+6.
"""
import asyncio, operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langgraph.errors import GraphRecursionError

M = 3


class S(TypedDict, total=False):
    round: int
    max_rounds: int
    results: Annotated[list[int], operator.add]


async def dispatcher(s):
    return {"round": 0}


async def agent(task):
    return {"results": [task["i"]]}


async def aggregate(s):
    return {}


async def grader(s):
    return {}


async def rewriter(s):
    return {"round": s["round"] + 1}


async def synthesizer(s):
    return {}


def fan(s):
    return [Send("retrieval_agent", {"i": i}) for i in range(M)]


def after_grade(s):
    return "rewriter" if s["round"] < s["max_rounds"] else "synthesizer"


def build():
    g = StateGraph(S)
    for name, fn in [("dispatcher", dispatcher), ("retrieval_agent", agent), ("aggregate", aggregate),
                     ("grader", grader), ("rewriter", rewriter), ("synthesizer", synthesizer)]:
        g.add_node(name, fn)
    g.add_edge(START, "dispatcher")
    g.add_conditional_edges("dispatcher", fan, ["retrieval_agent"])
    g.add_edge("retrieval_agent", "aggregate")
    g.add_edge("aggregate", "grader")
    g.add_conditional_edges("grader", after_grade, ["rewriter", "synthesizer"])
    g.add_conditional_edges("rewriter", fan, ["retrieval_agent"])
    g.add_edge("synthesizer", END)
    return g.compile()


async def min_limit(r):
    g = build()
    for lim in range(1, 80):
        try:
            await g.ainvoke({"max_rounds": r}, {"recursion_limit": lim})
            return lim
        except GraphRecursionError:
            continue
    return None


async def main():
    for r in (0, 1, 2, 5):
        lim = await min_limit(r)
        print(f"R={r}: minimum completing recursion_limit={lim}  (plan formula 4R+6={4 * r + 6}, configured 4R+10={4 * r + 10})")


asyncio.run(main())
