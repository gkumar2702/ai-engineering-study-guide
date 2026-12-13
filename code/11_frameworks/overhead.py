"""What a framework costs before any model is called: import time and per-call overhead.

Import time: a fresh interpreter imports each package; the time for `python -c pass` is subtracted (best of 3).
Per-call overhead: the same 3-step pipeline (three trivial functions) as plain calls, a LangChain LCEL chain,
a LangGraph graph (without and with a checkpointer), and a LlamaIndex Workflow. Median of 2,000 calls (200 for
the async workflow). A model call takes 300 ms to 30 s, so compare these numbers against that.
Run: python overhead.py
"""
import asyncio
import statistics
import subprocess
import sys
import time
from typing import TypedDict

IMPORTS = {
    "plain Python (baseline)": "pass",
    "langchain_core.runnables": "import langchain_core.runnables",
    "langgraph.graph": "import langgraph.graph",
    "llama_index.core": "import llama_index.core",
    "agents (OpenAI Agents SDK)": "import agents",
    "dspy": "import dspy",
}


def import_ms(stmt: str) -> float:
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        subprocess.run([sys.executable, "-W", "ignore", "-c", stmt], check=True, capture_output=True)
        best = min(best, time.perf_counter() - start)
    return best * 1000


def per_call_us(fn, n: int = 2000) -> float:
    for _ in range(50):
        fn()
    times = []
    for _ in range(n):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1e6


def step1(x): return {"text": x["text"].strip()}
def step2(x): return {"text": x["text"].lower()}
def step3(x): return {"text": x["text"] + "!"}


def plain():
    return step3(step2(step1({"text": " Hello "})))


def build_lcel():
    from langchain_core.runnables import RunnableLambda
    chain = RunnableLambda(step1) | RunnableLambda(step2) | RunnableLambda(step3)
    return lambda: chain.invoke({"text": " Hello "})


def build_langgraph(checkpoint: bool):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph

    class S(TypedDict):
        text: str
    g = StateGraph(S)
    for name, fn in (("a", step1), ("b", step2), ("c", step3)):
        g.add_node(name, fn)
    g.add_edge(START, "a"); g.add_edge("a", "b"); g.add_edge("b", "c"); g.add_edge("c", END)
    app = g.compile(checkpointer=InMemorySaver() if checkpoint else None)
    counter = iter(range(10 ** 9))
    if checkpoint:                                   # a new thread each call, so state doesn't grow
        return lambda: app.invoke({"text": " Hello "}, {"configurable": {"thread_id": str(next(counter))}})
    return lambda: app.invoke({"text": " Hello "})


def build_llamaindex_workflow():
    from llama_index.core.workflow import Event, StartEvent, StopEvent, Workflow, step

    class A(Event):
        text: str

    class B(Event):
        text: str

    class Flow(Workflow):
        @step
        async def one(self, ev: StartEvent) -> A:
            return A(text=step1({"text": ev.text})["text"])

        @step
        async def two(self, ev: A) -> B:
            return B(text=step2({"text": ev.text})["text"])

        @step
        async def three(self, ev: B) -> StopEvent:
            return StopEvent(result=step3({"text": ev.text})["text"])

    flow, loop = Flow(timeout=10), asyncio.new_event_loop()

    async def once():
        return await flow.run(text=" Hello ")        # run() must be called inside a running event loop
    return lambda: loop.run_until_complete(once())


if __name__ == "__main__":
    base = import_ms("pass")
    print(f"{'import':<30}{'ms (minus interpreter start)':>30}")
    for label, stmt in IMPORTS.items():
        print(f"{label:<30}{(import_ms(stmt) - base if stmt != 'pass' else base):>30.0f}"
              + ("   (interpreter start itself)" if stmt == "pass" else ""))
    print(f"\n{'3-step pipeline':<36}{'µs per call':>12}")
    rows = [("plain function calls", plain, 2000), ("LangChain LCEL chain", build_lcel(), 2000),
            ("LangGraph, no checkpointer", build_langgraph(False), 2000),
            ("LangGraph, InMemorySaver", build_langgraph(True), 2000),
            ("LlamaIndex Workflow (async)", build_llamaindex_workflow(), 200)]
    for label, fn, n in rows:
        print(f"{label:<36}{per_call_us(fn, n):>12.1f}")
