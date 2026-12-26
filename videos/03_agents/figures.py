"""Numbers shown on screen, computed with the study guide's own code."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "code/03_agents"))
import agent_loop as A
import side_effects as S
from idempotency import PaymentAPI, refund_with_retry

R = json.loads((HERE / "agent_figures.json").read_text())


def experiments() -> dict:
    """Counts from agent_figures.json. The summaries were read and labelled by hand."""
    designs = {}
    for r in R["errors"]:
        d = designs.setdefault(r["design"], {"n": 0, "found": 0, "right": 0})
        d["n"] += 1; d["found"] += r["found"]; d["right"] += r["right"] in r["answer"].lower()
    assert all(d["n"] == 10 and d["found"] == d["right"] for d in designs.values())
    tools = {str(n): {"right": sum(r["picked"] == r["right"] for r in R["tools"] if r["n"] == n), "tokens": next(r["prompt_tokens"] for r in R["tools"] if r["n"] == n)} for n in (5, 20, 40)}
    c = R["compaction"]
    broke = {k: sum(r[k]["call"] == r["tool"] for r in c) for k in ("full", "summary", "pinned")}
    return {"designs": designs, "tools": tools, "broke": broke, "kept": len(R["labels"]["summary_kept_rule"]),
            "asked_again": sum(r["confirmed"]["call"] == "ask_user" for r in c), "went_ahead": sum(r["confirmed"]["call"] == r["tool"] for r in c)}


def guide_runs() -> dict:
    """Results of the simulations in code/03_agents."""
    refunds = {}
    for label, key in (("no key", None), ("with key", "ticket-42:refund")):
        api = PaymentAPI(); refund_with_retry(api, "A100", 49.99, key); refunds[label] = len(api.refunds)
    race = {}
    for label, spend in (("read", S.spend_read_then_write), ("atomic", S.spend_atomic)):
        db = S.make_budget(100); race[label] = {"paid": spend(db, [70, 60]), "left": S.remaining(db)}
    trip = S.Bookings()
    def full():
        raise S.StepFailed("no rooms")
    S.run_saga([S.Step("flight", lambda: trip.book("flight"), lambda: trip.cancel("flight")), S.Step("car", lambda: trip.book("car"), lambda: trip.cancel("car")), S.Step("hotel", full, lambda: None)], ask_person=print)
    stuck = lambda messages, tools: A.tool_call(len(messages), "get_order", order_id="Z9")
    return {"refunds": refunds, "race": race, "saga": trip.log, "stuck": A.run_agent(stuck, "where is Z9?", max_steps=4, verbose=False)}


start, step = 1500, 500
prompts = [start + step * i for i in range(20)]
FIGURES = {"model": {}, "names": {}, "docs": {}, "x": experiments(), "runs": guide_runs(), "web": json.loads((HERE / "web_figures.json").read_text()),
           "reliability": {str(p): [[n, 100 * p ** n] for n in range(0, 31)] for p in (0.95, 0.99)},
           "passk": [[k, 100 * 0.9 ** k] for k in range(1, 9)],
           "context": {"prompts": [[i + 1, p] for i, p in enumerate(prompts)], "last": prompts[-1], "total": sum(prompts)}}

if __name__ == "__main__":
    print(json.dumps({k: v for k, v in FIGURES.items() if k != "reliability"}))
    print([round(FIGURES["reliability"][p][n][1], 1) for p in ("0.95", "0.99") for n in (10, 20)])
