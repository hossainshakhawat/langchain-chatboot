import asyncio, operator, time, inspect
from dataclasses import dataclass
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langgraph.runtime import Runtime

print("StateGraph.__init__ sig:", inspect.signature(StateGraph.__init__))

class In(TypedDict):
    n: int
class Out(TypedDict):
    peak: int
    results: list[int]
class S(In, Out, total=False):
    results: Annotated[list[int], operator.add]

@dataclass
class Ctx:
    sem: asyncio.Semaphore | None

cur = 0
peak = 0

async def worker(task: dict, runtime: Runtime[Ctx]):
    global cur, peak
    sem = runtime.context.sem
    async def body():
        global cur, peak
        cur += 1; peak = max(peak, cur)
        await asyncio.sleep(0.05)
        cur -= 1
    if sem:
        async with sem:
            await body()
    else:
        await body()
    return {"results": [task["i"]]}

async def plan(state):
    return {}

def route(state):
    return [Send("worker", {"i": i}) for i in range(state["n"])]

async def fin(state):
    return {"peak": peak}

def build(**node_kw):
    g = StateGraph(S, input_schema=In, output_schema=Out, context_schema=Ctx)
    g.add_node("plan", plan)
    g.add_node("worker", worker, **node_kw)
    g.add_node("fin", fin)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", route, ["worker"])
    g.add_edge("worker", "fin")
    g.add_edge("fin", END)
    return g.compile()

async def run(label, cfg, sem_n):
    global cur, peak
    cur = peak = 0
    g = build()
    ctx = Ctx(asyncio.Semaphore(sem_n) if sem_n else None)
    out = await g.ainvoke({"n": 8}, cfg, context=ctx)
    print(f"{label}: peak={out['peak']} results={sorted(out['results'])} keys={sorted(out)}")

async def main():
    await run("no cap at all", {}, None)
    await run("max_concurrency=2 only (no semaphore)", {"max_concurrency": 2}, None)
    await run("semaphore=3 only", {}, 3)
    await run("max_concurrency=2 + semaphore=3", {"max_concurrency": 2}, 3)
    await run("max_concurrency=1 only", {"max_concurrency": 1}, None)

    # ---- timeout semantics
    from langgraph.types import TimeoutPolicy
    from langgraph.errors import NodeTimeoutError
    print("TimeoutPolicy sig:", inspect.signature(TimeoutPolicy))
    async def slow_worker(task, runtime: Runtime[Ctx]):
        async with runtime.context.sem:
            await asyncio.sleep(0.3)
        return {"results": [task["i"]]}
    g = StateGraph(S, input_schema=In, output_schema=Out, context_schema=Ctx)
    g.add_node("plan", plan)
    g.add_node("worker", slow_worker, timeout=TimeoutPolicy(run_timeout=0.5))
    g.add_node("fin", fin)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", route, ["worker"])
    g.add_edge("worker", "fin"); g.add_edge("fin", END)
    gg = g.compile()
    t = time.monotonic()
    try:
        out = await gg.ainvoke({"n": 4}, {}, context=Ctx(asyncio.Semaphore(1)))
        print("timeout test: NO error, results", out["results"], f"{time.monotonic()-t:.2f}s")
    except Exception as e:
        print("timeout test: node timeout fired while queued on semaphore (4 tasks x0.3s, N=1, run_timeout=0.5):",
              type(e).__name__, f"{time.monotonic()-t:.2f}s")

    # ---- transactional super-step: one branch raises
    async def bad_worker(task, runtime):
        if task["i"] == 1:
            raise RuntimeError("boom")
        return {"results": [task["i"]]}
    g = StateGraph(S, input_schema=In, output_schema=Out, context_schema=Ctx)
    g.add_node("plan", plan); g.add_node("worker", bad_worker); g.add_node("fin", fin)
    g.add_edge(START, "plan"); g.add_conditional_edges("plan", route, ["worker"])
    g.add_edge("worker", "fin"); g.add_edge("fin", END)
    try:
        await g.compile().ainvoke({"n": 3}, {}, context=Ctx(None))
    except Exception as e:
        print("raising branch -> whole invoke raises:", type(e).__name__, e)

    # ---- super-step count / recursion limit
    from langgraph.errors import GraphRecursionError
    class L(TypedDict):
        c: int
    async def inc(s): return {"c": s["c"] + 1}
    def r(s): return "inc" if s["c"] < 100 else END
    g = StateGraph(L); g.add_node("inc", inc); g.add_edge(START, "inc"); g.add_conditional_edges("inc", r)
    try:
        await g.compile().ainvoke({"c": 0}, {"recursion_limit": 10})
    except GraphRecursionError as e:
        print("recursion error type OK:", type(e).__name__)
    # how many steps does start->inc->inc.. take with limit 10
    out = None
    for lim in (4, 5, 6):
        try:
            g2 = StateGraph(L); g2.add_node("inc", inc); g2.add_edge(START, "inc")
            g2.add_conditional_edges("inc", lambda s: "inc" if s["c"] < 3 else END)
            out = await g2.compile().ainvoke({"c": 0}, {"recursion_limit": lim})
            print(f"3 node executions fit in recursion_limit={lim}: yes")
        except GraphRecursionError:
            print(f"3 node executions fit in recursion_limit={lim}: no")

    # ---- mermaid
    g = build()
    m = g.get_graph().draw_mermaid()
    print("draw_mermaid ok, chars:", len(m))
    from langgraph.graph.state import CompiledStateGraph
    print("CompiledStateGraph import ok:", type(g) is CompiledStateGraph)

asyncio.run(main())
