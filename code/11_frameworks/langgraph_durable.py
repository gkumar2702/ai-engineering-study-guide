"""LangGraph durable execution: a real crash and resume, retries, parallel fan-out, approval, time travel, step limits.

Graph: plan -> search x3 in parallel (Send) -> call_refund_api (RetryPolicy) -> approve (interrupt) -> finish
1. A child process runs the graph and is killed (os._exit) inside call_refund_api.
2. This process opens the same SQLite checkpoint and resumes the thread: plan and the three searches don't run
   again; call_refund_api fails twice with a transient error and the retry policy runs it a third time.
3. The run pauses at the approval interrupt; resuming with "approve" finishes it.
4. Time travel: resuming an old checkpoint replays the stored answer; update_state(as_node=...) forks a branch.
5. A graph that loops forever stops at the recursion limit.
Run: python langgraph_durable.py        Needs: pip install langgraph langgraph-checkpoint-sqlite
"""
import operator
import os
import sqlite3
import subprocess
import sys
import tempfile
from typing import Annotated, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, Send, interrupt

WORK = os.environ.get("WORK_DIR", tempfile.gettempdir())
DB, LOG = os.path.join(WORK, "checkpoints.db"), os.path.join(WORK, "executions.log")
CONFIG = {"configurable": {"thread_id": "refund-A1001"}}


class State(TypedDict):
    order_id: str
    sources: list[str]
    evidence: Annotated[list[str], operator.add]    # reducer: parallel branches append instead of overwriting
    refund_id: str
    decision: str
    result: str


def log(event: str) -> None:
    with open(LOG, "a") as f:
        f.write(event + "\n")


def plan(state: State) -> dict:
    log("plan")
    return {"sources": ["orders", "payments", "tickets"]}


def fan_out(state: State) -> list[Send]:
    return [Send("search", {"order_id": state["order_id"], "source": s}) for s in state["sources"]]


def search(arg: dict) -> dict:
    log(f"search:{arg['source']}")
    return {"evidence": [f"{arg['source']}: record for {arg['order_id']}"]}


def call_refund_api(state: State) -> dict:
    attempts = sum(1 for line in open(LOG) if line.startswith("call_refund_api")) + 1
    log(f"call_refund_api attempt {attempts}")
    if os.environ.get("CRASH") == "1":
        os._exit(1)                                  # the process dies: no exception handler, no cleanup
    if attempts <= 3:                                # attempt 1 was the crash; 2 and 3 fail; 4 succeeds
        raise ConnectionError("refund API timed out")
    return {"refund_id": "rf_7781"}


def approve(state: State) -> dict:
    decision = interrupt({"question": f"Issue refund {state['refund_id']} for {state['order_id']}?",
                          "evidence": state["evidence"]})
    log(f"approve:{decision}")
    return {"decision": decision}


def finish(state: State) -> dict:
    log("finish")
    return {"result": "refund issued" if state["decision"] == "approve" else "refund cancelled"}


def build(checkpointer):
    g = StateGraph(State)
    g.add_node("plan", plan)
    g.add_node("search", search)
    g.add_node("call_refund_api", call_refund_api,
               retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.01, retry_on=ConnectionError))
    g.add_node("approve", approve)
    g.add_node("finish", finish)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", fan_out, ["search"])
    g.add_edge("search", "call_refund_api")
    g.add_edge("call_refund_api", "approve")
    g.add_edge("approve", "finish")
    g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer)


def open_graph():
    return build(SqliteSaver(sqlite3.connect(DB, check_same_thread=False)))


def loop_forever():
    g = StateGraph(TypedDict("S", {"n": int}))
    g.add_node("think", lambda s: {"n": s["n"] + 1})
    g.add_edge(START, "think")
    g.add_conditional_edges("think", lambda s: "think")          # never routes to END
    return g.compile()


if __name__ == "__main__":
    if sys.argv[1:] == ["--child"]:
        open_graph().invoke({"order_id": "A1001", "evidence": []}, CONFIG, durability="sync")
        sys.exit(0)

    for path in (DB, LOG):
        if os.path.exists(path):
            os.remove(path)
    child = subprocess.run([sys.executable, __file__, "--child"], env={**os.environ, "CRASH": "1"})
    print(f"1. child process exited with code {child.returncode} inside call_refund_api")
    print("   executions so far:", ", ".join(open(LOG).read().split("\n")[:-1]))

    graph = open_graph()                             # a new process would do exactly this
    print(f"2. resume: next node from checkpoint = {graph.get_state(CONFIG).next}")
    for update in graph.stream(None, CONFIG, stream_mode="updates", durability="sync"):
        for node, value in update.items():
            print(f"   update from {node}: {value if node != '__interrupt__' else value[0].value['question']}")
    print("   executions after resume:", ", ".join(open(LOG).read().split("\n")[5:-1]))

    out = graph.invoke(Command(resume="approve"), CONFIG)
    print(f"3. resumed with 'approve' -> {out['result']}; evidence {len(out['evidence'])} items")

    history = list(graph.get_state_history(CONFIG))
    before = next(s for s in history if s.next == ("approve",))
    replay = graph.invoke(Command(resume="reject"), before.config)
    print(f"4. time travel: {len(history)} checkpoints saved. Resuming the checkpoint before approval with "
          f"'reject' -> {replay['result']} (the stored 'approve' answer is replayed)")
    fork = graph.update_state(before.config, {"decision": "reject"}, as_node="approve")   # a new branch
    forked = graph.invoke(None, fork)
    print(f"   update_state(as_node='approve') with 'reject', then continue -> {forked['result']}")
    print(f"   latest state on the thread: {graph.get_state(CONFIG).values['result']}; "
          f"{len(list(graph.get_state_history(CONFIG)))} checkpoints; 'finish' ran "
          f"{open(LOG).read().count('finish')} times")

    try:
        loop_forever().invoke({"n": 0}, {"recursion_limit": 6})
    except GraphRecursionError as e:
        print(f"5. loop stopped: {type(e).__name__}: {str(e).splitlines()[0]}")
