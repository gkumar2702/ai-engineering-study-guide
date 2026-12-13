"""Why serving engines use continuous batching and paged KV cache memory.

1. Static vs continuous batching: a discrete-time simulation of one GPU decoding token by token.
   A decode step takes 12 ms + 0.3 ms per sequence in the batch (decoding is limited by reading the weights
   from memory, so a bigger batch costs little extra time per step). Static batching starts a batch and
   waits for its longest sequence; continuous batching replaces finished sequences at every step.
2. Contiguous vs paged KV cache: how many requests fit when each request reserves memory for its maximum
   length up front, versus allocating fixed-size blocks as it grows (PagedAttention; the paper used 16-token
   blocks, current vLLM defaults to 64).
Run: python batching_sim.py
"""
import numpy as np

STEP_BASE_MS, STEP_PER_SEQ_MS, PREFILL_MS = 12.0, 0.3, 25.0
MAX_BATCH = 32


def workload(n: int, rate_per_s: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1000 / rate_per_s, n))                 # ms
    out_len = np.clip(rng.lognormal(np.log(150), 0.8, n), 10, 1500).astype(int)  # output tokens
    return arrivals, out_len


def simulate(arrivals, out_len, continuous: bool):
    n = len(arrivals)
    t, nxt = 0.0, 0
    queue, running = [], {}                    # running: request -> tokens still to generate
    first_token, done = np.full(n, np.nan), np.full(n, np.nan)
    busy_slots = steps = 0
    while nxt < n or queue or running:
        while nxt < n and arrivals[nxt] <= t:
            queue.append(nxt)
            nxt += 1
        if not running and not queue:
            t = arrivals[nxt]                   # idle until the next arrival
            continue
        if continuous or not running:          # static batching admits only when the batch is empty
            joined = []
            while queue and len(running) < MAX_BATCH:
                r = queue.pop(0)
                running[r] = out_len[r]
                joined.append(r)
            if joined:
                t += PREFILL_MS                 # process the new prompts, producing their first token
                for r in joined:
                    first_token[r] = t
                    running[r] -= 1
        t += STEP_BASE_MS + STEP_PER_SEQ_MS * len(running)
        busy_slots += sum(1 for v in running.values() if v > 0)
        steps += 1
        for r in list(running):
            if running[r] <= 0:
                continue                        # finished, waiting for the rest of a static batch
            running[r] -= 1
            if running[r] == 0:
                done[r] = t                     # recorded once, when the last token is produced
                if continuous:
                    del running[r]
        if not continuous and all(v <= 0 for v in running.values()):
            running.clear()                     # the whole batch finishes together
    latency = done - arrivals
    ttft = first_token - arrivals
    return {"throughput": out_len.sum() / (np.nanmax(done) / 1000),
            "ttft_p50": np.median(ttft), "ttft_p95": np.percentile(ttft, 95),
            "lat_p50": np.median(latency), "lat_p95": np.percentile(latency, 95),
            "slots_used": busy_slots / (steps * MAX_BATCH)}


def kv_capacity(budget_tokens: int, max_len: int, block: int, prompt, out_len):
    """Requests that fit at once, and the share of reserved KV memory actually holding tokens."""
    used = prompt + out_len
    contiguous = np.full(len(used), max_len)               # reserve prompt + max output up front
    rows = [("contiguous (reserve max length)", contiguous)]
    for b in ([block] if isinstance(block, int) else block):           # blocks allocated as the sequence grows
        rows.append((f"paged, {b}-token blocks", np.ceil(used / b) * b))
    return {name: (int(budget_tokens // r.mean()), used.sum() / r.sum()) for name, r in rows}


if __name__ == "__main__":
    print(f"One GPU, batch up to {MAX_BATCH}; 2,000 requests, median output 150 tokens (long tail to 1,500)")
    _, lens = workload(2000, 1)
    cap = MAX_BATCH / ((STEP_BASE_MS + STEP_PER_SEQ_MS * MAX_BATCH) / 1000) / lens.mean()
    print(f"Mean output {lens.mean():.0f} tokens; a full batch serves at most {cap:.1f} requests/s\n")
    print(f"{'Load':<10}{'Batching':<12}{'tokens/s':>9}{'TTFT p50':>10}{'TTFT p95':>10}"
          f"{'latency p50':>13}{'latency p95':>13}{'slots used':>12}")
    for rate in (1, 3, 6):
        arrivals, out_len = workload(2000, rate)
        for name, cont in (("static", False), ("continuous", True)):
            r = simulate(arrivals, out_len, cont)
            print(f"{rate:>3} req/s  {name:<12}{r['throughput']:>9.0f}{r['ttft_p50'] / 1000:>9.2f}s{r['ttft_p95'] / 1000:>9.2f}s"
                  f"{r['lat_p50'] / 1000:>12.2f}s{r['lat_p95'] / 1000:>12.2f}s{r['slots_used']:>12.0%}")
    rng = np.random.default_rng(1)
    prompt = rng.integers(200, 1500, 5000)
    _, out_len = workload(5000, 10, seed=1)
    budget = int(53.9e9 // (128 * 1024))       # Llama-3.1-8B KV budget on an 80 GB GPU, from gpu_memory.py
    print(f"\nKV cache for {budget:,} tokens (Llama-3.1-8B on 80 GB); prompts 200-1,500 tokens, max length 4,096:")
    for name, (fit, eff) in kv_capacity(budget, 4096, (16, 64), prompt, out_len).items():
        print(f"  {name:<34} {fit:>4} requests at once, {eff:.0%} of reserved memory holds tokens")
