"""Back-of-envelope numbers for an LLM system design: cost per request and per day, the effect
of prompt caching, routing and batching, latency from TTFT and time per output token,
concurrency from Little's law, and whether peak traffic fits the API rate limits.

Prices and Build-tier limits are from the Claude docs (December 2026). TTFT and decode speed
are assumptions for the example; measure your own.
Run: python capacity.py
"""
from dataclasses import dataclass

# USD per million tokens: base input, cache read, output
PRICES = {
    "claude-sonnet-5-5": {"input": 2.00, "cache_read": 0.10, "output": 10.00},
    "claude-haiku-5-5": {"input": 0.10, "cache_read": 0.01, "output": 0.50},   # prompts up to 100k tokens
}
# Build tier: requests, uncached input tokens and output tokens per minute, per model
BUILD_LIMITS = {"rpm": 10_000, "itpm": 5_000_000, "otpm": 1_000_000}


@dataclass
class Workload:
    requests_per_day: float
    peak_factor: float        # peak rate / average rate
    input_tokens: int         # total input per request
    cached_tokens: int        # part of the input served from the prompt cache
    output_tokens: int


def cost_per_request(w: Workload, model: str, cache: bool = True, batch: bool = False) -> float:
    p = PRICES[model]
    cached = w.cached_tokens if cache else 0
    usd = ((w.input_tokens - cached) * p["input"] + cached * p["cache_read"]
           + w.output_tokens * p["output"]) / 1e6
    return usd * (0.5 if batch else 1.0)          # Message Batches API: 50% of standard prices


def peak_per_minute(w: Workload) -> dict:
    rpm = w.requests_per_day / 1440 * w.peak_factor
    return {"rpm": rpm,
            "itpm_uncached": rpm * (w.input_tokens - w.cached_tokens),
            "itpm_no_cache": rpm * w.input_tokens,
            "otpm": rpm * w.output_tokens}


def latency_s(ttft_s: float, output_tokens: int, tokens_per_s: float) -> float:
    """End-to-end time for a non-streamed reply: first token, then one token per decode step."""
    return ttft_s + (output_tokens - 1) / tokens_per_s


if __name__ == "__main__":
    w = Workload(requests_per_day=2_000_000, peak_factor=3, input_tokens=3000, cached_tokens=2400,
                 output_tokens=300)
    print("Workload: 2M requests/day, peak 3x average, 3,000 input tokens (2,400 cacheable), 300 output")

    print("1) Cost")
    for label, model, kw in [("Sonnet 5.5, no caching", "claude-sonnet-5-5", {"cache": False}),
                             ("Sonnet 5.5, prompt caching", "claude-sonnet-5-5", {}),
                             ("Haiku 5.5, prompt caching", "claude-haiku-5-5", {}),
                             ("Sonnet 5.5, caching + Batch API", "claude-sonnet-5-5", {"batch": True})]:
        c = cost_per_request(w, model, **kw)
        print(f"  {label:<34} ${c:.5f}/request  ${c * w.requests_per_day:>9,.0f}/day")
    for share in (0.4, 0.6, 0.8):
        blended = (share * cost_per_request(w, "claude-haiku-5-5")
                   + (1 - share) * cost_per_request(w, "claude-sonnet-5-5"))
        label = f"route {share:.0%} to Haiku, rest to Sonnet"
        print(f"  {label:<34} ${blended:.5f}/request  ${blended * w.requests_per_day:>9,.0f}/day")

    print("2) Peak traffic vs Build-tier limits for one model")
    peak = peak_per_minute(w)
    checks = [("requests/min", peak["rpm"], "rpm"), ("input tokens/min, no caching", peak["itpm_no_cache"], "itpm"),
              ("input tokens/min, with caching", peak["itpm_uncached"], "itpm"),
              ("output tokens/min", peak["otpm"], "otpm")]
    for label, need, key in checks:
        limit = BUILD_LIMITS[key]
        print(f"  {label:<32} need {need:>12,.0f}  limit {limit:>10,}  "
              f"{'fits' if need <= limit else 'OVER'} ({need / limit:.0%})")

    print("3) Latency and concurrency (assumed TTFT 0.6 s, 50 output tokens/s)")
    total = latency_s(0.6, w.output_tokens, 50)
    peak_rps = peak["rpm"] / 60
    print(f"  time to first token 0.60 s; full reply {total:.2f} s")
    print(f"  peak arrival rate {peak_rps:.1f} requests/s -> {peak_rps * total:.0f} requests in flight "
          f"(Little's law: L = arrival rate x time in system)")
