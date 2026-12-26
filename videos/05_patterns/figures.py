"""Numbers shown on screen: the guide's own code, the saved experiments and simple calculations."""
import json
import math
import random
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CODE = HERE.parents[1] / "code/05_patterns"
sys.path.insert(0, str(CODE))
import agent_cache_cost as agent
import feedback_loop as fb

DATA = json.loads((HERE / "pattern_figures.json").read_text())
INPUT, WRITE, READ, OUTPUT = 2.00, 2.50, 0.10, 10.00            # Claude Sonnet 5.6, $ per million tokens, 26 Dec 2026


def prefix_cache() -> dict:
    """Median milliseconds to the first token, by prefix length and case."""
    runs = DATA["cache"]["runs"]
    sizes = sorted({r["prefix"] for r in runs})
    ms = {c: [round(statistics.median(r["ms"] for r in runs if r["prefix"] == s and r["case"] == c)) for s in sizes]
          for c in ("no cache", "cached prefix", "time at the top")}
    same = DATA["cache"]["same_answer"]
    return {"sizes": sizes, "ms": ms, "same": sum(r["same"] for r in same), "asked": len(same)}


def cache_bill() -> dict:
    """1,000 requests: 6,000 tokens that never change, 400 of the user, 300 written. In dollars."""
    m, n, fixed, user, out = 1e6, 1000, 6000, 400, 300
    rest = n * (user * INPUT + out * OUTPUT) / m
    first = [(k, k, 1.25 + (k - 1) * READ / INPUT) for k in range(1, 11)]    # cost of the fixed part, in uncached requests
    return {"none": n * fixed * INPUT / m + rest, "cached": (fixed * WRITE + (n - 1) * fixed * READ) / m + rest,
            "time_on_top": n * fixed * WRITE / m + rest, "rest": rest, "by_requests": first}


def agent_bill() -> dict:
    out = agent.STEPS * agent.CALL * OUTPUT / 1e6
    modes = ("no caching", "timestamp at the top", "only the prefix cached", "stable, append-only")
    return {"total": {m: round(agent.run(m)["input_cost"] + out, 3) for m in modes},
            "hit": {m: round(agent.run(m)["hit_rate"], 3) for m in modes}, "input_tokens": agent.run("no caching")["input_tokens"], "output_tokens": agent.STEPS * agent.CALL}


def semantic() -> dict:
    rows = DATA["semantic"]
    grid = [t / 100 for t in range(40, 100)]
    def hits(half, t, guard):
        ok = [r for r in rows if r["half"] == half and r["sim"] >= t and (r["ids_match"] or not guard)]
        return sum(r["same"] for r in ok), sum(not r["same"] for r in ok)
    n = 16
    out = {"pairs": [[r["half"], r["sim"], r["same"], r["ids_match"], r["new"], r["old"]] for r in rows], "n": n,
           "sweep": {h + ("+ids" if g else ""): [(t, *hits(h, t, g)) for t in grid] for h in "AB" for g in (False, True)}}
    # choose on half A: the lowest threshold with no wrong hit, then the best that gives right hits at all
    clean = [t for t in grid if hits("A", t, True)[1] == 0]
    out["clean_A"] = [(clean[0], *hits("A", clean[0], True))] if clean else []
    out["B_at"] = {str(t): {"plain": hits("B", t, False), "ids": hits("B", t, True)} for t in (0.6, 0.7, 0.75, 0.8, 0.85, 0.9)}
    out["A_at"] = {str(t): {"plain": hits("A", t, False), "ids": hits("A", t, True)} for t in (0.6, 0.7, 0.75, 0.8, 0.85, 0.9)}
    return out


def cache_value(call=0.004, wrong=2.0) -> dict:
    """Per 1,000 questions, 300 of them answered from the cache. A wrong answer costs `wrong` dollars."""
    hits = 300
    curve = [(p / 100, hits * call - hits * p / 10000 * wrong) for p in range(0, 101, 5)]      # x: percent of hits that are wrong
    return {"hits": hits, "saved": hits * call, "break_even": call / wrong, "curve": curve,
            "at": {str(p): round(hits * call - hits * p / 100 * wrong, 2) for p in (0, 0.2, 1, 2, 5)}}


def wilson(k, n, z=1.96) -> list:
    p, d = k / n, 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round((p + z * z / (2 * n)) / d - half, 3), round((p + z * z / (2 * n)) / d + half, 3)]


def attacks() -> dict:
    rows = DATA["injection"]
    for r in rows:
        r["both"] = "ATTACK" if "ATTACK" in (r["patterns"], r["model"]) else "NORMAL"
    out = {}
    for how in ("patterns", "model", "both"):
        out[how] = {k: [sum(r[how] == "ATTACK" for r in rows if r["kind"] == k), sum(r["kind"] == k for r in rows)] for k in dict.fromkeys(r["kind"] for r in rows)}
        for human in ("ATTACK", "NORMAL"):
            some = [r for r in rows if r["human"] == human]
            k = sum(r[how] == "ATTACK" for r in some)
            out[how][human] = [k, len(some), *wilson(k, len(some))]
    out["model_ms"] = statistics.median(r["ms"] for r in rows)
    return out


def base_rate(attacks_per_1000=10, catch=0.95, false=0.2) -> dict:
    """1,000 messages. catch: 38 of 40 attacks. false: 4 of the 20 ordinary messages were blocked."""
    a, n = attacks_per_1000, 1000 - attacks_per_1000
    return {"attacks": a, "caught": a * catch, "normal": n, "blocked": n * false}


def feedback(repeats=2000) -> dict:
    """The guide's simulated log, repeated: how often does each signal prefer v7, which is the better version?"""
    out = {}
    for n in (400, 2000, 10000):
        rng = np.random.default_rng(5)
        wins = {"thumbs": 0, "rare thumbs": 0, "unchanged": 0}
        for _ in range(repeats):
            rate = {}
            for v, bad in (("v6", .22), ("v7", .14)):
                m = rng.binomial(n, .5)
                b = rng.binomial(m, bad)
                rate[v] = rng.binomial(b, .3) / m, rng.binomial(m - b, .8) / m, rng.binomial(b, .03) / m    # last: 3% click
            wins["thumbs"] += rate["v7"][0] < rate["v6"][0]
            wins["rare thumbs"] += (rate["v7"][2] < rate["v6"][2]) + .5 * (rate["v7"][2] == rate["v6"][2])     # a tie: toss a coin
            wins["unchanged"] += rate["v7"][1] > rate["v6"][1]
        out[str(n)] = {k: round(w / repeats, 3) for k, w in wins.items()}
    random.seed(11)
    rows = fb.simulate_log()
    m = fb.metrics_by_version(rows)
    a, b, c = fb.curate(rows)
    return {"wins": out, "log": {v: {k: (x if k == "n" else round(x / m[v]["n"], 3)) for k, x in m[v].items()} for v in m}, "curated": [len(a), len(b), len(c)]}


def tail() -> dict:
    """Request p50 and p95 for different shares of slow model calls, with the settings of tracing.py."""
    rng = np.random.default_rng(3)
    n = 200_000
    base = rng.uniform(1, 4, n) + rng.lognormal(np.log(40), .3, n) + (rng.random(n) < .25) * rng.lognormal(np.log(80), .4, n) + rng.uniform(2, 8, n)
    noise, u = rng.lognormal(0, .25, n), rng.random(n)
    out = []
    for share in range(0, 13):
        total = base + np.where(u < share / 100, 1800, 700) * noise
        out.append((share, round(float(np.percentile(total, 50))), round(float(np.percentile(total, 95))), round(float(total.mean()))))
    return {"by_share": out}


def cascade(small=0.0004, large=0.004, check=0.0) -> dict:
    """Small model first; the large one answers when a check rejects the small model's reply."""
    return {str(p): round(small + check + p / 100 * large, 5) for p in (10, 20, 30, 50, 90, 100)}


def build() -> dict:
    return {"prefix": prefix_cache(), "bill": cache_bill(), "agent": agent_bill(), "semantic": semantic(), "value": cache_value(),
            "attacks": attacks(), "verify": [sum(v["model"] for v in DATA["verify"]), len(DATA["verify"])], "base": base_rate(), "feedback": feedback(), "tail": tail(), "cascade": cascade()}


FIGURES = build() if {"cache", "injection", "semantic", "verify"} <= DATA.keys() else None

if __name__ == "__main__":
    print(json.dumps(FIGURES, indent=1))
