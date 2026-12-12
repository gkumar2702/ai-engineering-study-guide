"""A tool-calling agent loop with the guards interviewers ask about: a step limit,
repeated-call detection, tool errors returned to the model, and human approval
for risky tools.

`run_agent` takes any `llm(messages, tools) -> (stop_reason, content_blocks)` callable
that speaks the Anthropic Messages format. `claude_llm` calls the real API;
`scripted_llm` replays fixed replies so the loop can be tested without an API key.
Run: python agent_loop.py
"""
import json
from collections import Counter

# ---------- Tools: plain functions plus a JSON schema the model sees ----------
ORDERS = {"A100": {"status": "shipped", "total": 49.99}, "A101": {"status": "processing", "total": 120.0}}

def get_order(order_id: str) -> dict:
    if order_id not in ORDERS:
        raise KeyError(f"No order {order_id}. Order ids look like A100.")
    return {"order_id": order_id, **ORDERS[order_id]}

def issue_refund(order_id: str, reason: str) -> dict:
    if ORDERS.get(order_id, {}).get("status") != "shipped":
        raise ValueError("Only shipped orders can be refunded.")
    return {"refund_id": f"RF-{order_id}", "amount": ORDERS[order_id]["total"]}

TOOLS = {
    "get_order": {
        "fn": get_order, "risky": False,
        "spec": {"name": "get_order", "description": "Look up an order's status and total by id, e.g. A100.",
                 "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}},
                                  "required": ["order_id"]}},
    },
    "issue_refund": {
        "fn": issue_refund, "risky": True,       # moves money: needs approval
        "spec": {"name": "issue_refund", "description": "Refund a shipped order in full.",
                 "input_schema": {"type": "object",
                                  "properties": {"order_id": {"type": "string"}, "reason": {"type": "string"}},
                                  "required": ["order_id", "reason"]}},
    },
}

# ---------- The loop ----------
def run_agent(llm, user_message, tools=TOOLS, max_steps=6, max_repeats=2,
              approve=lambda name, args: False, verbose=True):
    messages = [{"role": "user", "content": user_message}]
    specs = [t["spec"] for t in tools.values()]
    calls = Counter()
    for step in range(1, max_steps + 1):
        stop_reason, content = llm(messages, specs)
        messages.append({"role": "assistant", "content": content})
        if stop_reason != "tool_use":                         # model gave its final answer
            return next((b["text"] for b in content if b["type"] == "text"), ""), step
        results = []
        for block in (b for b in content if b["type"] == "tool_use"):
            name, args = block["name"], block["input"]
            key = (name, json.dumps(args, sort_keys=True))
            calls[key] += 1
            is_error = True
            if calls[key] > max_repeats:                      # same call again: break the loop
                output = "This exact call already ran twice. Do not repeat it; answer or ask the user."
            elif name not in tools:
                output = f"Unknown tool {name}. Available: {', '.join(tools)}"
            elif tools[name]["risky"] and not approve(name, args):
                output = "A human reviewer declined this action. Tell the user it needs manual review."
            else:
                try:
                    output, is_error = json.dumps(tools[name]["fn"](**args)), False
                except Exception as e:                        # errors go back to the model as text
                    output = f"{type(e).__name__}: {e}"
            if verbose:
                print(f"  step {step}: {name}({args}) -> {'ERROR ' if is_error else ''}{output}")
            results.append({"type": "tool_result", "tool_use_id": block["id"],
                            "content": output, "is_error": is_error})
        messages.append({"role": "user", "content": results})
    return f"Stopped after {max_steps} steps without a final answer.", max_steps

# ---------- Model adapters ----------
def claude_llm(messages, tools, model="claude-sonnet-5-5"):
    """Real model. Needs: pip install anthropic, ANTHROPIC_API_KEY set."""
    from anthropic import Anthropic
    resp = Anthropic().messages.create(model=model, max_tokens=1024, tools=tools, messages=messages,
                                       system="You are an order-support agent. Use tools; never guess order data.")
    content = []
    for b in resp.content:
        if b.type == "text":
            content.append({"type": "text", "text": b.text})
        elif b.type == "tool_use":
            content.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
    return resp.stop_reason, content

def scripted_llm(replies):
    """Fake model for tests: returns the next scripted reply on every call."""
    it = iter(replies)
    return lambda messages, tools: next(it)

def tool_call(i, name, **args):
    return ("tool_use", [{"type": "tool_use", "id": f"t{i}", "name": name, "input": args}])

def final(text):
    return ("end_turn", [{"type": "text", "text": text}])

if __name__ == "__main__":
    print("1) Normal run, refund approved by a policy (auto-approve under $100):")
    llm = scripted_llm([tool_call(1, "get_order", order_id="A100"),
                        tool_call(2, "issue_refund", order_id="A100", reason="arrived damaged"),
                        final("Refund RF-A100 for $49.99 is on its way.")])
    approve_small = lambda name, args: ORDERS.get(args["order_id"], {}).get("total", float("inf")) < 100
    print("  answer:", run_agent(llm, "A100 arrived damaged, refund it", approve=approve_small))

    print("2) Tool error: the model sees it and recovers:")
    llm = scripted_llm([tool_call(1, "get_order", order_id="a100"),
                        tool_call(2, "get_order", order_id="A100"),
                        final("Order A100 has shipped.")])
    print("  answer:", run_agent(llm, "where is a100?"))

    print("3) A stuck model repeating the same call:")
    stuck = lambda messages, tools: tool_call(len(messages), "get_order", order_id="Z9")
    print("  answer:", run_agent(stuck, "where is Z9?", max_steps=4))
