"""An automated research loop: propose a change, run the experiment, keep what helps.

This is the structure of FunSearch (DeepMind, 2023) and AlphaEvolve (2025): a proposer
suggests a new version of a program, an evaluator scores it automatically, and the best
versions are kept and used as parents for the next proposals. In those systems the
proposer is an LLM writing code. Here, so the loop runs on a laptop with no API key, the
proposer makes random changes to the weights of a scoring function; propose_with_llm()
shows where an LLM call would go.

Problem: online bin packing, the problem FunSearch improved. Items of size 1-100 arrive
one at a time and each must go into a bin of capacity 100 before the next arrives. A
priority function scores each open bin that fits the item; the item goes into the
highest-scoring bin, or a new bin if none fits. Best Fit (prefer the bin left with the
smallest gap) is the standard heuristic. Score: bins used relative to the lower bound
ceil(total size / 100); lower is better.

The search sees only 20 training instances. Results are reported on 200 held-out
instances from the same distribution and 200 from a different one.
"""
import math
import random

CAPACITY = 100
N_FEATURES = 6


def bin_features(item, remaining):
    gap = remaining - item                       # space left in the bin after placing the item
    return [-gap / CAPACITY,                     # small gap good: this term alone is Best Fit
            float(gap == 0),                     # exact fit
            float(0 < gap <= 5),                 # gaps of different sizes: a gap too small for
            float(5 < gap <= 15),                # later items is wasted space, a larger one
            float(15 < gap <= 25),               # may still be filled
            (gap / CAPACITY) ** 2]


def pack(items, weights):
    bins = []
    for item in items:
        best, best_score = None, -math.inf
        for i, remaining in enumerate(bins):
            if remaining >= item:
                score = sum(w * f for w, f in zip(weights, bin_features(item, remaining)))
                if score > best_score:
                    best, best_score = i, score
        if best is None:
            bins.append(CAPACITY - item)
        else:
            bins[best] -= item
    return len(bins)


def first_fit(items):
    bins = []
    for item in items:
        for i, remaining in enumerate(bins):
            if remaining >= item:
                bins[i] -= item
                break
        else:
            bins.append(CAPACITY - item)
    return len(bins)


def instances(n, seed, dist="weibull", size=500):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        if dist == "weibull":                    # FunSearch's Weibull(45, 3) benchmark shape
            items = [min(CAPACITY, max(1, round(rng.weibullvariate(45, 3)))) for _ in range(size)]
        else:                                    # a different distribution: sizes 20-60
            items = [rng.randint(20, 60) for _ in range(size)]
        out.append(items)
    return out


def excess(packer, data):
    """Average bins used above the lower bound, as a percentage of the lower bound."""
    total = 0.0
    for items in data:
        lb = math.ceil(sum(items) / CAPACITY)
        total += (packer(items) - lb) / lb
    return 100 * total / len(data)


def propose_random(parent, rng, scale=0.5):
    child = list(parent)
    for _ in range(rng.randint(1, 2)):
        child[rng.randrange(N_FEATURES)] += rng.gauss(0, scale)
    return child


def propose_with_llm(parent_code, parent_score):           # not run: needs an API key
    """What FunSearch and AlphaEvolve do instead of random changes: show the model the
    best program so far and its score, and ask for an improved version."""
    import anthropic
    client = anthropic.Anthropic()
    response = client.beta.messages.create(
        model="claude-opus-5-5",
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": (
            "This Python function scores bins for online bin packing; the item goes to the "
            f"highest-scoring bin. It uses {parent_score:.2f}% more bins than the lower bound "
            "on our test set. Write an improved version with the same signature. Return only "
            f"the code.\n\n{parent_code}")}],
    )
    if response.stop_reason == "refusal":
        return None
    return "".join(b.text for b in response.content if b.type == "text")


def search(train, generations=60, children=12, keep=4, seed=0):
    rng = random.Random(seed)
    start = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]            # begin from Best Fit
    population = [(excess(lambda it: pack(it, start), train), start)]
    log = []
    for g in range(generations):
        for _ in range(children):
            parent = rng.choice(population)[1]
            child = propose_random(parent, rng)
            population.append((excess(lambda it: pack(it, child), train), child))
        population = sorted(population)[:keep]
        log.append(population[0][0])
    return population[0], log


if __name__ == "__main__":
    train = instances(20, seed=1)
    held_out = instances(200, seed=2)
    shifted = instances(200, seed=3, dist="uniform")
    (train_score, best), log = search(train)
    print("Search: 60 generations x 12 proposals, each scored on 20 training instances")
    print("Best training score by generation (% bins above lower bound):")
    print("  " + "  ".join(f"g{g}: {log[g]:.2f}" for g in [0, 9, 19, 29, 39, 49, 59]))
    print("Best weights found:", [round(w, 2) for w in best], "\n")
    print(f"{'heuristic':<22}{'training':>10}{'held-out':>10}{'other dist':>12}")
    rows = [("First Fit", first_fit),
            ("Best Fit", lambda it: pack(it, [1, 0, 0, 0, 0, 0])),
            ("found by search", lambda it: pack(it, best))]
    for name, packer in rows:
        print(f"{name:<22}{excess(packer, train):>10.2f}{excess(packer, held_out):>10.2f}"
              f"{excess(packer, shifted):>12.2f}")
