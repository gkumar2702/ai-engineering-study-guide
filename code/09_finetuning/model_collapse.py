"""Model collapse: training each model generation on the previous generation's output.

The "language" has 2,000 words with Zipf frequencies (a few common words, a long tail
of rare ones). Generation 0 is fitted to 50,000 words of real text. Each later
generation is fitted to 50,000 words sampled from the generation before. The model
is a unigram (word-frequency) model, so the effect on rare words is easy to see.

Four ways to build each generation's training data:
  replace           only the previous model's samples
  replace, top-p    the same, but sampled with top-p 0.95 (as chat models often are)
  accumulate        all earlier data, real and synthetic, plus the new samples
  keep 20% real     80% new samples, 20% fresh real text
Shumailov et al. (Nature, 2024) show the first case loses the tails; Gerstgrasser et
al. (2024) show that accumulating data instead of replacing it avoids collapse.
"""
import numpy as np

VOCAB, N_TOKENS, GENERATIONS = 2000, 50_000, 10


def true_distribution():
    p = 1.0 / np.arange(1, VOCAB + 1) ** 1.1
    return p / p.sum()


def fit(tokens):
    counts = np.bincount(tokens, minlength=VOCAB)
    return counts / counts.sum()


def sample(rng, p, n, top_p=1.0):
    if top_p < 1.0:                                   # drop the least likely words
        order = np.argsort(-p)
        keep = order[: np.searchsorted(np.cumsum(p[order]), top_p) + 1]
        q = np.zeros_like(p)
        q[keep] = p[keep]
        p = q / q.sum()
    return rng.choice(VOCAB, size=n, p=p)


def report(p, true):
    rare = np.arange(VOCAB) >= VOCAB // 10            # the 90% least common words
    alive = (p > 0).mean()
    tail = p[rare].sum() / true[rare].sum()           # tail mass kept, relative to the truth
    entropy = -(p[p > 0] * np.log2(p[p > 0])).sum()
    return alive, tail, entropy


def run(mode, seed=0):
    rng = np.random.default_rng(seed)
    true = true_distribution()
    data = sample(rng, true, N_TOKENS)
    model = fit(data)
    history = [report(model, true)]
    pool = [data]
    for _ in range(GENERATIONS):
        new = sample(rng, model, N_TOKENS, top_p=0.95 if mode == "replace, top-p" else 1.0)
        if mode == "accumulate":
            pool.append(new)
            data = np.concatenate(pool)
        elif mode == "keep 20% real":
            data = np.concatenate([new[: int(0.8 * N_TOKENS)], sample(rng, true, int(0.2 * N_TOKENS))])
        else:
            data = new
        model = fit(data)
        history.append(report(model, true))
    return history


if __name__ == "__main__":
    true = true_distribution()
    print(f"True distribution: {VOCAB:,} words, entropy {report(true, true)[2]:.2f} bits\n")
    modes = ["replace", "replace, top-p", "accumulate", "keep 20% real"]
    results = {m: run(m) for m in modes}
    print("Words the model can still produce (share of vocabulary) / tail mass kept")
    print(f"{'gen':<5}" + "".join(f"{m:>21}" for m in modes))
    for g in range(GENERATIONS + 1):
        print(f"{g:<5}" + "".join(f"{h[g][0]:>12.0%} / {h[g][1]:>4.0%}" for h in results.values()))
    print("\nEntropy after 10 generations (bits):",
          ", ".join(f"{m} {h[-1][2]:.2f}" for m, h in results.items()))
