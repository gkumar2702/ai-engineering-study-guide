"""Input cost of one 50-step agent task under different cache behaviour.

Every step resends the tools, the system prompt and the whole history, then adds one tool call and its result.
"""

STEPS, TOOLS, SYSTEM = 50, 5_000, 3_000        # steps, and tokens in the fixed prefix
CALL, RESULT = 150, 1_050                      # tokens added per step: the model's tool call, the tool's result
INPUT, WRITE, READ, OUTPUT = 2.00, 2.50, 0.10, 10.00   # Claude Sonnet 5.6, $ per million tokens


def run(mode: str, change_at: int = 25) -> dict:
    """Assumes each step starts within the cache lifetime (5 minutes) of the step before it."""
    read = write = uncached = 0
    cached = 0                                 # tokens at the start of the prompt that match the last request
    for step in range(1, STEPS + 1):
        prompt = TOOLS + SYSTEM + (step - 1) * (CALL + RESULT)
        if mode == "no caching":
            uncached += prompt
            continue
        if mode == "timestamp at the top":
            cached = 0                         # the first tokens differ, so nothing after them matches
        if mode == "tool list changes once" and step == change_at:
            cached = 0                         # tools come first in the prompt
        if mode == "only the prefix cached":
            read += cached
            write += TOOLS + SYSTEM - cached
            uncached += prompt - TOOLS - SYSTEM
            cached = TOOLS + SYSTEM
            continue
        read += cached
        write += prompt - cached
        cached = prompt
    total = read + write + uncached
    dollars = (read * READ + write * WRITE + uncached * INPUT) / 1e6
    return {"hit_rate": read / total, "input_tokens": total, "input_cost": dollars}


MODES = ["no caching", "timestamp at the top", "only the prefix cached", "tool list changes once", "stable, append-only"]

if __name__ == "__main__":
    output = STEPS * CALL * OUTPUT / 1e6
    print(f"{'':24s}{'hit rate':>9s}{'input $':>9s}{'total $':>9s}")
    for mode in MODES:
        r = run(mode)
        print(f"{mode:24s}{r['hit_rate']:9.1%}{r['input_cost']:9.3f}{r['input_cost'] + output:9.3f}")
    print(f"\ninput tokens per task: {r['input_tokens']:,}; output tokens: {STEPS * CALL:,}")
