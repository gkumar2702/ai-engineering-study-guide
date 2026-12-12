"""LangGraph: state, checkpoints and a human-approval interrupt.

The graph plans a refund, pauses for a human decision, then executes or cancels.
The checkpointer saves state after every step under a thread_id, so the run can
pause for hours and resume later (in production, use a Postgres or SQLite saver).
Run: python langgraph_approval.py      Needs: pip install langgraph
"""
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class State(TypedDict):
    order_id: str
    amount: float
    decision: str
    result: str


def plan(state: State) -> dict:
    # In a real agent an LLM would decide this; here the plan is fixed.
    return {"amount": 120.0}


def human_review(state: State) -> dict:
    # interrupt() saves the state and stops the run; the value is shown to the reviewer.
    decision = interrupt({"question": f"Refund ${state['amount']} for {state['order_id']}?"})
    return {"decision": decision}


def execute(state: State) -> dict:
    if state["decision"] == "approve":
        return {"result": f"Refunded ${state['amount']} on {state['order_id']}"}
    return {"result": "Refund cancelled by reviewer"}


builder = StateGraph(State)
builder.add_node("plan", plan)
builder.add_node("human_review", human_review)
builder.add_node("execute", execute)
builder.add_edge(START, "plan")
builder.add_edge("plan", "human_review")
builder.add_edge("human_review", "execute")
builder.add_edge("execute", END)
graph = builder.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "ticket-42"}}
first = graph.invoke({"order_id": "A101", "decision": "", "result": ""}, config)
print("paused, asking:", first["__interrupt__"][0].value)
print("next node:", graph.get_state(config).next)

# Later (another request, even another process with a persistent saver): resume the thread
final = graph.invoke(Command(resume="approve"), config)
print("result:", final["result"])
print("checkpoints saved:", len(list(graph.get_state_history(config))))
