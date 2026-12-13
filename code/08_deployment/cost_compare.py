"""Cost per 1,000 requests: self-hosting vs an API.

Part 1 measures how batching changes throughput on this machine (facebook/opt-125m on the CPU, and on the
Apple GPU through MPS if available), and prices it at an assumed hourly cost.
Part 2 compares one self-hosted 80 GB GPU with Claude API prices. The GPU price and its throughput are
assumptions (stated below); change them to your own measurements.
Run: python cost_compare.py
Needs: pip install torch transformers
"""
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ---- Part 2 assumptions ---------------------------------------------------------------------------------
IN_TOKENS, OUT_TOKENS = 1500, 300                     # per request (a RAG answer)
API = {"Claude Haiku 5.5": (0.10, 0.50), "Claude Sonnet 5.5": (2.00, 10.00)}   # $ per million input / output tokens
GPU_PER_HOUR = 3.00                                   # assumed on-demand price of one 80 GB GPU; check current prices
GPU_REQ_PER_S = 10                                    # assumed requests/s for an 8B model at the latency target
MIN_REPLICAS = 2                                      # always on, so one failure doesn't take the service down


def api_cost_per_1k(price_in: float, price_out: float) -> float:
    return 1000 * (IN_TOKENS * price_in + OUT_TOKENS * price_out) / 1e6


def gpu_cost_per_1k(utilization: float, req_per_s: float = GPU_REQ_PER_S) -> float:
    return 1000 * GPU_PER_HOUR / (req_per_s * 3600 * utilization)


@torch.no_grad()
def measure_batching(device: str, batches=(1, 8, 32), new_tokens: int = 64):
    tok = AutoTokenizer.from_pretrained("facebook/opt-125m", padding_side="left")
    model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m").to(device).eval()
    prompt = "Summarize the refund policy for a customer whose order arrived late and damaged. " * 4
    results = []
    for b in batches:
        enc = tok([prompt] * b, return_tensors="pt", padding=True).to(device)
        kw = dict(max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        model.generate(**enc, **kw)                                         # warm-up
        secs = float("inf")
        for _ in range(3):                                                  # best of three runs
            if device == "mps":
                torch.mps.synchronize()
            start = time.perf_counter()
            model.generate(**enc, **kw)
            if device == "mps":
                torch.mps.synchronize()
            secs = min(secs, time.perf_counter() - start)
        results.append((b, b / secs, b * new_tokens / secs, secs))
    return results


if __name__ == "__main__":
    torch.set_num_threads(4)
    laptop_per_hour = 0.10                                                  # assumed cost of this machine per hour
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    print(f"Part 1: opt-125m, 64 new tokens per request, priced at ${laptop_per_hour:.2f}/hour\n")
    print(f"{'device':<7}{'batch':>6}{'requests/s':>12}{'tokens/s':>10}{'latency':>9}{'$ per 1,000 requests':>22}")
    for device in devices:
        for b, rps, tps, secs in measure_batching(device, batches=(1, 4, 8, 16, 32, 64)):
            print(f"{device:<7}{b:>6}{rps:>12.1f}{tps:>10.0f}{secs:>8.2f}s{1000 * laptop_per_hour / (rps * 3600):>22.4f}")

    print(f"\nPart 2: {IN_TOKENS:,} input + {OUT_TOKENS} output tokens per request")
    print(f"Assumed GPU: ${GPU_PER_HOUR:.2f}/hour, {GPU_REQ_PER_S} requests/s at full load, {MIN_REPLICAS} replicas minimum\n")
    for name, (pi, po) in API.items():
        print(f"  {name:<30} ${api_cost_per_1k(pi, po):7.3f} per 1,000 requests")
    print(f"\n  {'Self-hosted 8B model':<30}{'utilization':>12}{'$ per 1,000':>13}")
    for u in (0.1, 0.25, 0.5, 0.9):
        print(f"  {'':<30}{u:>12.0%}{gpu_cost_per_1k(u):>13.3f}")
    print(f"\n  Sensitivity at 50% utilization: " + ", ".join(
        f"{r} req/s -> ${gpu_cost_per_1k(0.5, r):.3f}" for r in (5, 10, 20)))
    fixed_per_day = MIN_REPLICAS * GPU_PER_HOUR * 24
    for name, (pi, po) in API.items():
        breakeven = fixed_per_day / (api_cost_per_1k(pi, po) / 1000)
        print(f"  {MIN_REPLICAS} GPUs cost ${fixed_per_day:.0f}/day; equal to {name} at {breakeven:,.0f} requests/day")
    print(f"  Capacity of {MIN_REPLICAS} GPUs: {MIN_REPLICAS * GPU_REQ_PER_S * 86400:,} requests/day at full load")
