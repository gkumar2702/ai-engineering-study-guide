"""Experiments for the topic 11 video. Results go to framework_figures.json, one key per part.

  python framework_figures.py crash engines ledger email hidden handoff chunks overhead     (a few minutes)
  python framework_figures.py dspy                                                         (local model, slow)

No API key. Agents run on scripted models; only the part "dspy" uses a real model (Qwen2.5-1.5B-Instruct, Apache 2.0).
Needs code/11_frameworks/requirements.txt.
"""
import asyncio
import collections
import json
import operator
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1] / "code/11_frameworks"
OUT = HERE / "framework_figures.json"
PY = [sys.executable, "-W", "ignore"]


def save(key: str, value) -> None:
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data[key] = value
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print(key, json.dumps(value, ensure_ascii=False)[:1500], flush=True)


# ---- crash and resume: the guide's script, with the three durability modes -------------------------------------
def crash(runs: int = 10) -> None:
    source = (CODE / "langgraph_durable.py").read_text()

    def one(mode: str) -> dict:
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "flow.py"
            old = 'CONFIG, durability="sync")\n        sys.exit(0)'
            assert source.count(old) == 1
            script.write_text(source.replace(old, old.replace("sync", mode)))
            r = subprocess.run([*PY, str(script)], env={**os.environ, "WORK_DIR": d}, capture_output=True, text=True)
            lines = (Path(d) / "executions.log").read_text().split("\n")[:-1]
            died = lines.index("call_refund_api attempt 1") + 1
            again = []
            for step in lines[died:]:
                if step.startswith("call_refund_api") and "call_refund_api" in again:
                    break
                again.append(step.split(" ")[0])
            return {"again": sorted(again), "error": (re.findall(r"errors\.(\w+)", r.stderr) or [None])[-1]}

    result = {}
    for mode in ("sync", "async", "exit"):
        with ThreadPoolExecutor(3) as pool:
            rows = list(pool.map(one, [mode] * runs))
        result[mode] = {"runs": runs, "plan_again": sum("plan" in r["again"] for r in rows),
                        "searches_again": [sum(s.startswith("search") for s in r["again"]) for r in rows],
                        "refund_again": sum("call_refund_api" in r["again"] for r in rows),
                        "errors": collections.Counter(r["error"] for r in rows if r["error"])}
    save("crash", result)


def engines(runs: int = 3) -> None:
    result = {}
    for engine in ("dbos", "temporal"):
        rows = []
        for _ in range(runs):
            with tempfile.TemporaryDirectory() as d:
                r = subprocess.run([*PY, str(CODE / "durable_engines.py"), engine], env={**os.environ, "WORK_DIR": d},
                                   capture_output=True, text=True, check=True)
                rows.append([line.strip() for line in r.stdout.splitlines()])
        result[engine] = {"runs": runs, "all_equal": all(r == rows[0] for r in rows), "output": rows[0]}
    save("engines", result)


# ---- the refund is booked, then the process dies before the step is saved --------------------------------------
def pay(db: str, key: str | None) -> None:
    """A payment service. With a key, the same refund is booked only once."""
    con = sqlite3.connect(db, timeout=30)
    con.execute("CREATE TABLE IF NOT EXISTS refunds (key TEXT UNIQUE, amount INT)")
    con.execute("INSERT OR IGNORE INTO refunds VALUES (?, 120)", (key,))
    con.commit()
    con.close()


def step_refund(use_key: bool) -> str:
    pay(os.environ["LEDGER"], "refund-A1001" if use_key else None)
    if os.environ.get("CRASH") == "1":
        os._exit(1)
    return "booked"


# The same thing without a framework: one table that remembers finished steps
class Steps:
    def __init__(self, path: str, run: str):
        self.db, self.run = sqlite3.connect(path), run
        self.db.execute("CREATE TABLE IF NOT EXISTS steps (run TEXT, name TEXT, result TEXT, PRIMARY KEY (run, name))")

    def __call__(self, name: str, fn):
        row = self.db.execute("SELECT result FROM steps WHERE run = ? AND name = ?", (self.run, name)).fetchone()
        if row:
            return json.loads(row[0])
        result = fn()
        self.db.execute("INSERT INTO steps VALUES (?, ?, ?)", (self.run, name, json.dumps(result)))
        self.db.commit()
        return result


def log(event: str) -> None:
    with open(os.environ["LEDGER"] + ".log", "a") as f:
        f.write(event + "\n")


def note(name: str) -> str:
    log(name)
    return name


def run_flow(engine: str, use_key: bool) -> None:
    state = os.environ["LEDGER"] + ".state"
    if engine == "plain":
        step = Steps(state, "refund-A1001")
        for name in ("plan", "orders", "payments", "tickets"):
            step(name, lambda: note(name))
        step("refund", lambda: step_refund(use_key))
        step("finish", lambda: note("finish"))
    elif engine == "langgraph":
        from typing import Annotated, TypedDict

        from langgraph.checkpoint.sqlite import SqliteSaver
        from langgraph.graph import END, START, StateGraph
        g = StateGraph(TypedDict("S", {"done": Annotated[list, operator.add]}))
        g.add_node("plan", lambda s: {"done": [note("plan")]})
        g.add_node("refund", lambda s: {"done": [step_refund(use_key)]})
        g.add_node("finish", lambda s: {"done": [note("finish")]})
        for a, b in ((START, "plan"), ("plan", "refund"), ("refund", "finish"), ("finish", END)):
            g.add_edge(a, b)
        app = g.compile(checkpointer=SqliteSaver(sqlite3.connect(state, check_same_thread=False)))
        cfg = {"configurable": {"thread_id": "1"}}
        app.invoke({"done": []} if os.environ.get("CRASH") == "1" else None, cfg, durability="sync")
    elif engine == "dbos":
        from dbos import DBOS, SetWorkflowID

        @DBOS.step(name="plan")
        def plan() -> str:
            return note("plan")

        @DBOS.step(name="refund")
        def refund() -> str:
            return step_refund(use_key)

        @DBOS.step(name="finish")
        def finish() -> str:
            return note("finish")

        @DBOS.workflow(name="flow")
        def flow() -> str:
            plan()
            refund()
            return finish()

        DBOS(config={"name": "refunds", "system_database_url": f"sqlite:///{state}", "console_log_level": "CRITICAL"})
        DBOS.launch()
        if os.environ.get("CRASH") == "1":
            with SetWorkflowID("1"):
                flow()
        DBOS.retrieve_workflow("1").get_result()
        DBOS.destroy()


def ledger() -> None:
    result = {}
    for engine in ("plain", "langgraph", "dbos"):
        for use_key in (False, True):
            with tempfile.TemporaryDirectory() as d:
                env = {**os.environ, "LEDGER": f"{d}/ledger.db"}
                cmd = [*PY, __file__, "--flow", engine, str(int(use_key))]
                first = subprocess.run(cmd, env={**env, "CRASH": "1"}, capture_output=True)
                second = subprocess.run(cmd, env={**env, "CRASH": "0"}, capture_output=True, text=True)
                assert first.returncode == 1 and second.returncode == 0, second.stderr
                booked = sqlite3.connect(f"{d}/ledger.db").execute("SELECT count(*) FROM refunds").fetchone()[0]
                steps = Path(f"{d}/ledger.db.log").read_text().split()
                assert steps.count("plan") == 1 and steps.count("finish") == 1, steps
                result[f"{engine}, {'key' if use_key else 'no key'}"] = booked
    src = Path(__file__).read_text()
    body = re.search(r"class Steps:.*?return result\n", src, re.S)[0]
    save("ledger", {"refunds": result, "plain_steps_lines": len([x for x in body.splitlines() if x.strip()])})


# ---- an email before or after the pause ------------------------------------------------------------------------
def email() -> None:
    from typing import TypedDict

    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt
    result = {}
    for where in ("before", "after", "own step"):
        sent = []

        def approve(state):
            if where == "before":
                sent.append("mail")
            answer = interrupt("Refund 120 dollars?")
            if where == "after":
                sent.append("mail")
            return {"answer": answer}

        g = StateGraph(TypedDict("S", {"answer": str}))
        g.add_node("mail", lambda s: sent.append("mail") if where == "own step" else None)
        g.add_node("approve", approve)
        g.add_edge(START, "mail"); g.add_edge("mail", "approve"); g.add_edge("approve", END)
        app, cfg = g.compile(checkpointer=InMemorySaver()), {"configurable": {"thread_id": "1"}}
        app.invoke({"answer": ""}, cfg)
        paused = len(sent)
        app.invoke(Command(resume="yes"), cfg)
        result[where] = {"at_pause": paused, "at_end": len(sent)}
    save("email", result)


# ---- what a framework sends ------------------------------------------------------------------------------------
def tokens(text: str) -> int:
    from transformers import AutoTokenizer
    if not hasattr(tokens, "tok"):
        tokens.tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    return len(tokens.tok.encode(text))


def hidden() -> None:
    sys.path.insert(0, str(CODE))
    import inspect

    import agents_sdk_demo as d
    import dspy
    import dspy_demo
    from agents import Runner
    from dspy.utils import DummyLM
    from llama_index.core.prompts.default_prompts import DEFAULT_TEXT_QA_PROMPT
    from llama_index.core.prompts.chat_prompts import CHAT_TEXT_QA_PROMPT
    dspy.configure(lm=DummyLM([{"intent": "refund", "order_id": "A1001"}] * 3))
    program, msg = dspy.Predict(dspy_demo.Route), "please refund order A1001"
    program(message=msg)
    sent = dspy.settings.lm.history[-1]["messages"]
    own = inspect.getsource(dspy_demo.Route)
    result = {"dspy": {"own": own, "own_tokens": tokens(own), "sent": sent,
                       "sent_tokens": sum(tokens(m["content"]) for m in sent), "message_tokens": tokens(msg)}}

    seen = []

    class Spy(d.ScriptedModel):
        async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs,
                               tracing, **kw):
            seen.append({"system": system_instructions,
                         "tools": [{"name": t.name, "description": t.description, "schema": t.params_json_schema} for t in tools]
                         + [{"name": h.tool_name, "description": h.tool_description, "schema": h.input_json_schema} for h in handoffs],
                         "input": input if isinstance(input, str) else [i.get("type") or i.get("role") for i in input]})
            return await super().get_response(system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, **kw)

    asyncio.run(Runner.run(d.build(Spy()), "I want a refund for order A1001"))
    result["agents_sdk"] = seen
    result["llamaindex_qa_prompt"] = DEFAULT_TEXT_QA_PROMPT.get_template()
    result["llamaindex_chat_prompt"] = [str(m.content) for m in CHAT_TEXT_QA_PROMPT.message_templates]
    result["llamaindex_qa_tokens"] = tokens("\n".join(result["llamaindex_chat_prompt"]))
    save("hidden", result)


# ---- handoff or agent as a tool, guardrail in parallel or first ------------------------------------------------
def handoff() -> None:
    sys.path.insert(0, str(CODE))
    import agents_sdk_demo as d
    from agents import Agent, InputGuardrailTripwireTriggered, Runner

    class Boss(d.ScriptedModel):
        """The main agent: asks the refund agent as a tool, then answers itself."""
        async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, **kw):
            seen.append(("boss", input if isinstance(input, str) else len(input)))
            items = [] if isinstance(input, str) else input
            done = [i["output"] for i in items if i.get("type") == "function_call_output"]
            out = d.message("Answer to the customer: " + done[-1]) if done else d.tool_call("ask_refund_agent", {"input": "Refund for A1001?"})
            return d.ModelResponse(output=[out], usage=d.Usage(requests=1), response_id=None)

    class Worker(d.ScriptedModel):
        async def get_response(self, system_instructions, input, *a, **kw):
            seen.append(("refund", input if isinstance(input, str) else str(input[0].get("content"))))
            return await super().get_response(system_instructions, input, *a, **kw)

    text, seen, result = "I want a refund for order A1001", [], {}
    r = asyncio.run(Runner.run(d.build(Worker()), text))
    result["handoff"] = {"model_calls": len(seen), "last_agent": r.last_agent.name, "answer": r.final_output, "seen": list(seen)}
    seen.clear()
    worker = Agent(name="refund_agent", instructions="Look up the order, then decide the refund.", tools=[d.lookup_order], model=Worker())
    boss = Agent(name="main_agent", instructions="Answer the customer.", model=Boss(),
                 tools=[worker.as_tool("ask_refund_agent", "Decides refunds")])
    r = asyncio.run(Runner.run(boss, text))
    result["as_tool"] = {"model_calls": len(seen), "last_agent": r.last_agent.name, "answer": r.final_output, "seen": list(seen)}
    async def fast_check(ctx, agent, user_input):              # the same check without the 50 ms of the guide's script
        found = bool(re.search(r"\b(?:\d[ -]?){13,16}\b", str(user_input)))
        return d.GuardrailFunctionOutput(output_info={"card_number": found}, tripwire_triggered=found)

    fast = d.input_guardrail(fast_check, name="no_card_numbers")
    for name, guard in (("parallel", d.no_card_numbers), ("parallel, no wait", fast), ("first", d.no_card_numbers_first)):
        got = 0
        for _ in range(20):
            d.MODEL_CALLS[0] = 0
            try:
                asyncio.run(Runner.run(d.build(d.ScriptedModel(), guard), "Refund A1001, my card is 4111 1111 1111 1111"))
            except InputGuardrailTripwireTriggered:
                got += d.MODEL_CALLS[0] > 0
        result["guardrail " + name] = {"runs": 20, "model_saw_card": got}
    save("handoff", result)


# ---- chunk defaults, overhead: the guide's scripts -------------------------------------------------------------
def chunks() -> None:
    out = subprocess.run([*PY, str(CODE / "rag_frameworks.py")], capture_output=True, text=True, check=True).stdout
    rows = {}
    for line in out.splitlines():
        m = re.match(r"(.+?)\s{2,}(\d+)\s+(\d+)\s+(\d+)%\s+(\d+)%\s+(\d+)\s+(\d+)%\s+(\d+)%", line)
        if m:
            rows[m[1]] = dict(zip(("chunks", "median_tokens", "too_long", "hit3", "ctx3", "hit400", "hit1200"), map(int, m.groups()[1:])))
    save("chunks", {"corpus": next(x for x in out.splitlines() if x.startswith("Corpus")), "rows": rows})


def overhead() -> None:
    out = subprocess.run([*PY, str(CODE / "overhead.py")], capture_output=True, text=True, check=True).stdout
    save("overhead", {m[1].strip(): float(m[2]) for m in re.finditer(r"(?m)^(.+?)\s{2,}([\d.]+)(?:\s+\(.*)?$", out)})


if __name__ == "__main__":
    if sys.argv[1:2] == ["--flow"]:
        run_flow(sys.argv[2], sys.argv[3] == "1")
        sys.exit(0)
    for part in sys.argv[1:]:
        if part == "dspy":
            import dspy_test
            save("dspy", dspy_test.main())
        else:
            globals()[part]()
