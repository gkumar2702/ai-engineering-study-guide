"""Numbers shown on screen: the guide's own code, the saved experiments and simple calculations."""
import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "code/10_backend"))
import jobs
import load_balancing as lb

DATA = json.loads((HERE / "backend_figures.json").read_text())


def bucket(rate=2.0, burst=10) -> list:
    """15 requests at once, then one every 0.25 s for 5 s: [time, accepted, tokens left]."""
    tokens, last, out = float(burst), 0.0, []
    for t in [0.0] * 15 + [0.25 * i for i in range(1, 21)]:
        tokens, last = min(burst, tokens + (t - last) * rate), t
        ok = tokens >= 1
        tokens -= ok
        out.append([t, ok, round(tokens, 2)])
    return out


def durations() -> dict:
    """The request lengths of the load-balancing simulation, without any waiting."""
    rng = random.Random(0)
    d = sorted(rng.lognormvariate(0, 1.0) for _ in range(40_000))
    q = lambda p: round(d[int(p * len(d))], 2)
    return {"mean": round(statistics.fmean(d), 2), "p50": q(.5), "p95": q(.95), "p99": q(.99),
            "hist": [round(sum(i / 4 <= x < (i + 1) / 4 for x in d) / len(d), 4) for i in range(48)]}


FIGURES = {
    "jobs": {("key" if k else "none"): jobs.simulate(k) for k in (False, True)},
    "lb": {p: lb.simulate(p, .85)[1] for p in ("random", "round robin", "least connections", "power of two choices")},
    "bucket": bucket(), "durations": durations(), **DATA}

if __name__ == "__main__":
    print(json.dumps({k: v for k, v in FIGURES.items() if k not in DATA}))
