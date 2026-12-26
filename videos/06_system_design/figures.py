"""Numbers shown on screen: the guide's own code, the saved experiments and simple calculations."""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "code/06_system_design"))
import capacity as cap

DATA = json.loads((HERE / "system_figures.json").read_text())
SONNET, HAIKU = "claude-sonnet-5-5", "claude-haiku-5-5"      # Sonnet 5.6 has the same prices and limits (26 Dec 2026)
W = cap.Workload(requests_per_day=2_000_000, peak_factor=3, input_tokens=3000, cached_tokens=2400, output_tokens=300)
SPEND_CAP = {"Build": 1_000, "Scale": 200_000}               # dollars per month
SCALE_LIMITS = {"rpm": 13_000, "itpm": 10_000_000, "otpm": 2_000_000}


def cost() -> dict:
    p, day = cap.PRICES[SONNET], W.requests_per_day
    each = {"none": cap.cost_per_request(W, SONNET, cache=False), "cached": cap.cost_per_request(W, SONNET), "small": cap.cost_per_request(W, HAIKU)}
    each["routed"] = .6 * each["small"] + .4 * each["cached"]
    short = cap.Workload(2_000_000, 3, 3000, 2400, 200)
    each["short"] = cap.cost_per_request(short, SONNET)
    parts = {"new input": 600 * p["input"] / 1e6, "from the cache": 2400 * p["cache_read"] / 1e6, "output": 300 * p["output"] / 1e6}
    return {"each": each, "day": {k: v * day for k, v in each.items()}, "month": {k: v * day * 30 for k, v in each.items()}, "parts": parts,
            "cap_hours": {k: SPEND_CAP["Build"] / (each[k] * day) * 24 for k in each}}


def load() -> dict:
    pk = cap.peak_per_minute(W)
    full = cap.latency_s(.6, W.output_tokens, 50)
    return {"average": W.requests_per_day / 1440, **pk, "per_second": pk["rpm"] / 60, "full": full, "in_flight": pk["rpm"] / 60 * full,
            "of_build": {"rpm": pk["rpm"] / cap.BUILD_LIMITS["rpm"], "itpm": pk["itpm_no_cache"] / cap.BUILD_LIMITS["itpm"],
                         "itpm_cached": pk["itpm_uncached"] / cap.BUILD_LIMITS["itpm"], "otpm": pk["otpm"] / cap.BUILD_LIMITS["otpm"]},
            "routed_out": {"large": .4 * pk["otpm"], "small": .6 * pk["otpm"]}, "short_out": pk["rpm"] * 200}


def fallback(down=.005, minutes=30 * 1440) -> dict:
    """Minutes without any provider in 30 days. shared: part of the outages that hits both."""
    both = lambda s: s * down + ((1 - s) * down) ** 2
    return {"one": down * minutes, **{str(int(s * 100)): both(s) * minutes for s in (0, .1, .2, .5, 1)}}


def batch(docs=500_000, tin=4000, tout=500, chars=4) -> dict:
    p = cap.PRICES[SONNET]
    each = (tin * p["input"] + tout * p["output"]) / 1e6
    per_batch = min(100_000, int(256e6 / (tin * chars)))
    return {"live": each * docs, "batch": each * docs / 2, "per_batch": per_batch, "batches": math.ceil(docs / per_batch), "gb": docs * tin * chars / 1e9}


def router() -> dict:
    rows = DATA["router"]
    use = {"length": lambda r: r["length"], "embeddings": lambda r: r["knn"] >= .6}
    out = {}
    for k, f in use.items():
        miss = sum(bool(r["hard"]) and not f(r) for r in rows)
        waste = sum(not r["hard"] and f(r) for r in rows)
        out[k] = {"hard_to_small": miss, "easy_to_large": waste, "right": len(rows) - miss - waste}
    return out


def build() -> dict:
    s = DATA["storm"]
    return {"cost": cost(), "load": load(), "fallback": fallback(), "batch": batch(), "router": router(),
            "storm": {k: {"ok": v["ok"], "after": sum(v["ok"][30:]) / len(v["ok"][30:]), "sent": max(v["sent"])} for k, v in s.items()},
            "jitter": DATA["jitter"], "slots": DATA["slots"], "breaker": DATA["breaker"], "hedge": DATA["hedge"], "tenants": DATA["tenants"]}


FIGURES = build()

if __name__ == "__main__":
    print(json.dumps({k: v for k, v in FIGURES.items() if k not in ("storm", "tenants", "jitter")}, indent=1))
    print({k: (round(v["after"], 3), v["sent"]) for k, v in FIGURES["storm"].items()})
