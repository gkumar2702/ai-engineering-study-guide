"""OpenAI Agents SDK: tools, a handoff, an input guardrail and a turn limit, run with a scripted model.

The SDK accepts any object that implements its Model interface, so a scripted model that decides from the
conversation (no API key, deterministic output) exercises the real runner: tool execution, handoffs,
guardrails and max_turns. Swap ScriptedModel() for a model name such as "gpt-5-mini" to use a real model.
Run: python agents_sdk_demo.py        Needs: pip install openai-agents
"""
import asyncio
import json
import re

from agents import (Agent, GuardrailFunctionOutput, InputGuardrailTripwireTriggered, MaxTurnsExceeded, Runner,
                    function_tool, input_guardrail, set_tracing_disabled)
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.usage import Usage
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

set_tracing_disabled(True)                           # tracing exports to OpenAI by default; no key here
ORDERS = {"A1001": {"status": "delivered", "total": 120.0}, "A1002": {"status": "shipped", "total": 45.0}}
CALLS: list[str] = []
MODEL_CALLS = [0]


@function_tool
def lookup_order(order_id: str) -> str:
    """Look up an order's status and total by its id."""
    CALLS.append(f"lookup_order({order_id})")
    return json.dumps(ORDERS.get(order_id, {"error": "not found"}))


async def check_card_numbers(ctx, agent, user_input) -> GuardrailFunctionOutput:
    await asyncio.sleep(0.05)                        # stands in for a classifier or moderation call
    text = user_input if isinstance(user_input, str) else json.dumps(user_input)
    found = bool(re.search(r"\b(?:\d[ -]?){13,16}\b", text))
    return GuardrailFunctionOutput(output_info={"card_number": found}, tripwire_triggered=found)


no_card_numbers = input_guardrail(check_card_numbers, name="no_card_numbers")              # default: in parallel
no_card_numbers_first = input_guardrail(check_card_numbers, name="no_card_numbers", run_in_parallel=False)


def tool_call(name: str, args: dict) -> ResponseFunctionToolCall:
    return ResponseFunctionToolCall(id=f"fc_{name}", call_id=f"call_{name}_{len(CALLS)}", name=name,
                                    arguments=json.dumps(args), type="function_call", status="completed")


def message(text: str) -> ResponseOutputMessage:
    return ResponseOutputMessage(id="msg_1", role="assistant", status="completed", type="message",
                                 content=[ResponseOutputText(text=text, type="output_text", annotations=[])])


class ScriptedModel(Model):
    """Plays both agents: the triage agent hands refunds off; the refund agent looks the order up, then answers."""

    def __init__(self, always_call_tool: bool = False):
        self.always_call_tool = always_call_tool

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs,
                           tracing, **kwargs):
        MODEL_CALLS[0] += 1
        items = [{"role": "user", "content": input}] if isinstance(input, str) else input
        user = next(i["content"] for i in items if i.get("role") == "user")
        tool_outputs = [i["output"] for i in items if i.get("type") == "function_call_output"]
        order_id = (re.search(r"[A-Z]\d{4}", user) or [None])[0]
        if handoffs and "refund" in user.lower():                     # triage agent: hand off
            out = tool_call(handoffs[0].tool_name, {})
        elif self.always_call_tool or (tools and order_id and not any("status" in o for o in tool_outputs)):
            out = tool_call("lookup_order", {"order_id": order_id})
        elif tool_outputs:
            order = json.loads(next(o for o in reversed(tool_outputs) if "status" in o))
            verdict = "approved" if order["status"] == "delivered" else "not possible until delivery"
            out = message(f"Refund of ${order['total']:.2f} for {order_id}: {verdict}.")
        else:
            out = message("I can help with orders and refunds. What is your order id?")
        return ModelResponse(output=[out], usage=Usage(requests=1), response_id=None)

    async def stream_response(self, *args, **kwargs):
        raise NotImplementedError


def build(model: Model, guardrail=no_card_numbers) -> Agent:
    refund_agent = Agent(name="refund_agent", handoff_description="Handles refund requests",
                         instructions="Look up the order, then decide the refund.", tools=[lookup_order],
                         model=model)
    return Agent(name="triage_agent", instructions="Route the customer to the right specialist.",
                 handoffs=[refund_agent], input_guardrails=[guardrail], model=model)


async def main():
    triage = build(ScriptedModel())
    for text in ["I want a refund for order A1001", "Refund order A1002 please", "hello"]:
        CALLS.clear()
        result = await Runner.run(triage, text)
        print(f"{text!r:<36} -> [{result.last_agent.name}] {result.final_output}  tools: {CALLS or '-'}")
    for label, guard in (("card number, guardrail in parallel", no_card_numbers),
                         ("card number, guardrail first", no_card_numbers_first)):
        CALLS.clear()
        MODEL_CALLS[0] = 0
        try:
            await Runner.run(build(ScriptedModel(), guard), "Refund A1001, my card is 4111 1111 1111 1111")
        except InputGuardrailTripwireTriggered as e:
            print(f"{label:<36} -> blocked {e.guardrail_result.output.output_info}; before the block: "
                  f"{MODEL_CALLS[0]} model calls, tools {CALLS or '-'}")
    CALLS.clear()
    try:
        await Runner.run(build(ScriptedModel(always_call_tool=True)), "Refund A1001", max_turns=4)
    except MaxTurnsExceeded as e:
        print(f"{'model that keeps calling tools':<36} -> {type(e).__name__} after {len(CALLS)} tool calls: {e}")


if __name__ == "__main__":
    asyncio.run(main())
