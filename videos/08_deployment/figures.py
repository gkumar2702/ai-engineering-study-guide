"""Numbers shown on screen: the guide's own code, the saved experiments and simple calculations."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "code/08_deployment"))
import batching_sim as bs
import energy
import gpu_memory as gm
import release

DATA = json.loads((HERE / "deploy_figures.json").read_text())

# ---- API or own GPU: 1,500 input and 300 output tokens per request
IN, OUT = 1500, 300
API = {"small": (0.10, 0.50), "medium": (2.0, 10.0)}      # Claude Haiku 5.5, Claude Sonnet 5.6, $ per million tokens
GPU_HOUR, GPU_RPS, REPLICAS = 4.5, 10, 2                  # assumed: rent of one 80 GB GPU, requests a second, always on
ENGINEER_WEEK = 600                                       # assumed: one working day a week to look after the servers


def cost() -> dict:
    api = {k: 1000 * (IN * a + OUT * b) / 1e6 for k, (a, b) in API.items()}
    gpu = lambda u: 1000 * GPU_HOUR / (GPU_RPS * 3600 * u)
    day, person = REPLICAS * GPU_HOUR * 24, ENGINEER_WEEK / 7
    return {"api": api, "gpu": {str(u): gpu(u) for u in (.05, .1, .25, .5, .9)}, "curve": [[u, gpu(u / 100)] for u in range(4, 101)],
            "cross": 100 * gpu(1) / api["small"], "day": day, "even": {k: day / v * 1000 for k, v in api.items()},
            "even_person": {k: (day + person) / v * 1000 for k, v in api.items()}, "capacity": REPLICAS * GPU_RPS * 86400,
            "day3": day * 3 / REPLICAS, "even_three": (day * 3 / REPLICAS + person) / api["small"] * 1000,   # above 10 requests a second, two must carry the load when one fails
            "per_day": [[n * 1000, n * api["small"], day] for n in range(0, 1001, 50)]}


def memory() -> dict:
    s, b = gm.MODELS[2], gm.MODELS[3]
    def fit(m, gpu, by):                                   # the 2 GB reserve is needed on every 80 GB GPU
        budget = gm.concurrency(m, gpu, by, 4096, overhead_gb=2.0 * max(1, gpu // 80))
        return [round(budget[0], 1), budget[1]]
    return {"weights": {"8B": [s.weights_gb(x) for x in (2, 1, .5)], "70B": [b.weights_gb(x) for x in (2, 1, .5)]},
            "kv_4k_gb": {"8B": s.kv_bytes_per_token() * 4096 / 1e9, "70B": b.kv_bytes_per_token() * 4096 / 1e9},
            "fit": {"8B 24": fit(s, 24, 2), "8B 80": fit(s, 80, 2), "8B int4 24": fit(s, 24, .5), "70B 80": fit(b, 80, 2),
                    "70B int4 80": fit(b, 80, .5), "70B 320": fit(b, 320, 2)}}


def small_schedule(slots=3, lengths=(3, 9, 4, 5, 2, 6, 3)) -> dict:
    """Seven requests of different length on a server with three places: [request, place, start, end] in steps."""
    out = {}
    for mode in ("static", "continuous"):
        free, rows, t = [0] * slots, [], 0
        for i, n in enumerate(lengths):
            if mode == "static":
                if i % slots == 0:
                    t = max(free)
                rows.append([i, i % slots, t, t + n])
                free[i % slots] = t + n
            else:
                p = min(range(slots), key=lambda k: free[k])
                rows.append([i, p, free[p], free[p] + n])
                free[p] += n
        out[mode] = {"rows": rows, "steps": max(free), "used": sum(lengths) / (slots * max(free))}
    return out


def fixed_group_queue(rate: float = 3, every: int = 20, until: int = 600) -> list:
    """People in the queue every 20 seconds with fixed groups: the same rules as bs.simulate(continuous=False)."""
    a, n = bs.workload(2000, rate)
    t, i, began = 0.0, 0, np.full(len(a), np.inf)
    while i < len(a):
        t = max(t, a[i])
        k = min(i + bs.MAX_BATCH, int(np.searchsorted(a, t, side="right")))
        began[i:k] = t
        t += bs.PREFILL_MS + (n[i:k].max() - 1) * (bs.STEP_BASE_MS + bs.STEP_PER_SEQ_MS * (k - i))
        i = k
    return [int((a <= s * 1000).sum() - (began <= s * 1000).sum()) for s in range(0, until + 1, every)]


def batching() -> dict:
    out = []
    for rate in (1, 3, 6):
        a, n = bs.workload(2000, rate)
        for name, cont in (("static", False), ("continuous", True)):
            r = bs.simulate(a, n, cont)
            out.append({"rate": rate, "mode": name, "tokens_s": float(r["throughput"]), "wait50": float(r["ttft_p50"]) / 1000, "wait95": float(r["ttft_p95"]) / 1000, "used": float(r["slots_used"])})
    rng = np.random.default_rng(1)
    prompt, (_, n) = rng.integers(200, 1500, 5000), bs.workload(5000, 10, seed=1)
    kv = bs.kv_capacity(int(53.9e9 // (128 * 1024)), 4096, (16, 64), prompt, n)
    return {"sim": out, "small": small_schedule(), "queue": fixed_group_queue(), "lengths": [int(x) for x in np.minimum(prompt + n, 4096)[:100]],
            "kv": {k: [int(a), float(b)] for k, (a, b) in kv.items()}}


# ---- Autoscaling: one server answers 10 requests a second. Traffic rises from 15 to 45 a second between minute 10 and 15.
def traffic(minute: int) -> float:
    return 15 + 30 * min(1, max(0, (minute - 10) / 5))


def scale(start_minutes: int, planned: int | None = None, minutes: int = 40, count_coming: bool = True) -> dict:
    """Each minute the scaler asks for enough servers for 80% use, plus some to work off the queue. They are ready after start_minutes.
    Requests are answered in the order in which they arrive; the wait of a request ends when all earlier ones are answered."""
    ready, coming, queue, rows, came, went, starting = 2, [], 0.0, [], [0.0], [0.0], 0
    for m in range(minutes):
        ready += sum(n for t, n in coming if t == m)
        coming = [(t, n) for t, n in coming if t > m]
        for sec in range(60):
            new = traffic(m + sec / 60)
            came.append(came[-1] + new)
            went.append(min(came[-1], went[-1] + ready * 10))
        queue = came[-1] - went[-1]
        want = math.ceil(max(traffic(m), 45 if planned is not None and m >= planned else 0) / 8 + queue / 3000)
        have = ready + (sum(n for _, n in coming) if count_coming else 0)
        if want > have:
            coming.append((m + start_minutes, want - have))
            starting += (want - have) * start_minutes                               # you pay for a server while it starts, too
        rows.append([m, ready, round(queue)])
    a, w = np.array(came), np.array(went)
    wait = np.maximum(0, np.searchsorted(w, a - 1e-6) - np.arange(len(a)))       # seconds until everybody before is answered
    wait[np.searchsorted(w, a - 1e-6) >= len(w)] = 0
    return {"rows": [r + [int(wait[r[0] * 60 + 1:(r[0] + 1) * 60 + 1].max())] for r in rows], "longest": int(wait.max()),
            "waited": round(float(np.diff(a)[wait[1:] > 10].sum())), "most": max(r[1] for r in rows), "server_minutes": sum(r[1] for r in rows) + starting}


def canary(n=500) -> list:
    rng, out = np.random.default_rng(3), []
    for name, p in (("same", .040), ("+0.5", .045), ("+1", .050), ("+4", .080)):
        res, served = {}, []
        for _ in range(n):
            d, k = release.run_canary(.040, p, rng)
            res[d] = res.get(d, 0) + 1
            served.append(k)
        out.append({"name": name, "result": res, "served": float(np.median(served)), "extra": float(np.median(served)) * (p - .04)})
    return out


def noise() -> dict:
    """How often a canary with the same quality (4% bad) shows at least 5% bad, by number of requests."""
    f = lambda n, p, k: sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log(1 - p)) for i in range(k, n + 1))
    return {str(n): f(n, .04, math.ceil(.05 * n)) for n in (100, 300, 1000, 3000, 10000)}


def drift() -> dict:
    rng = np.random.default_rng(5)
    ref, longer = rng.lognormal(np.log(400), .6, 20000), rng.lognormal(np.log(520), .6, 20000)
    bins = np.quantile(ref, np.linspace(0, 1, 11)); bins[0], bins[-1] = 0, np.inf
    same = rng.lognormal(np.log(400), .6, 20000)
    edges = np.arange(0, 2001, 100)
    return {"same": release.psi(ref, same, bins), "longer": release.psi(ref, longer, bins),
            "hist": [(np.histogram(x, edges)[0] / len(x)).round(4).tolist() for x in (ref, longer)], "edges": edges.tolist()}


def cold() -> dict:
    return {f"{n} {q}": round(gb) for n, gb, q in (("8B", 16.1, "1 GB/s"), ("70B", 141.2, "1 GB/s"), ("70B int4", 35.3, "1 GB/s"))}


chat, think = energy.WORKLOADS[1], energy.WORKLOADS[2]
FIGURES = {
    "cost": cost(), "memory": memory(), "batching": batching(),
    "scale": {"cold5": scale(5), "cold1": scale(1), "planned": scale(5, planned=5), "forgets": scale(5, count_coming=False)}, "traffic": [traffic(m) for m in range(40)],
    "canary": canary(), "noise": noise(), "drift": drift(), "cold": cold(),
    "energy": {"chat": energy.WORKLOADS[0].wh(), "reasoning": think.wh(), "ratio": think.wh() / energy.WORKLOADS[0].wh(), "ratio_same_batch": think.wh() / chat.wh(), "share": energy.electricity_share_of_gpu_hour()[0]},
    "budget": {"requests": 1_000_000, "allowed": 10_000, "bad_day": 1_000_000 / 28 * .10}, **{k: DATA[k] for k in DATA if k != "spec"},
    **({"spec": DATA["spec"]} if "spec" in DATA else {}),
}
if __name__ == "__main__":
    show = {k: v for k, v in FIGURES.items() if k not in ("spec", "quant", "precision", "traffic", "drift")}
    show["cost"] = {k: v for k, v in show["cost"].items() if k not in ("curve", "per_day")}
    print(json.dumps(show, indent=None, default=str)[:9000])
    print({k: v for k, v in FIGURES["drift"].items() if k in ("same", "longer")})
