import numpy as np

def sample_next(logits, temperature=1.0, top_k=None, top_p=None, rng=np.random.default_rng()):
    if temperature == 0:                        # greedy decoding
        return int(np.argmax(logits))
    logits = np.asarray(logits, dtype=float) / temperature
    if top_k is not None:                       # keep the k highest logits
        kth = np.sort(logits)[-top_k]
        logits = np.where(logits < kth, -np.inf, logits)
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    if top_p is not None:                       # nucleus: smallest set with mass >= top_p
        order = np.argsort(probs)[::-1]
        cum = np.cumsum(probs[order])
        keep = order[: np.searchsorted(cum, top_p) + 1]
        mask = np.zeros_like(probs); mask[keep] = 1
        probs = probs * mask / (probs * mask).sum()
    return int(rng.choice(len(probs), p=probs))

logits = np.array([2.0, 1.0, 0.5, 0.1, -1.0])
for t in (0.2, 1.0, 2.0):
    p = np.exp(logits / t); p /= p.sum()
    print(f"T={t}: {np.round(p, 3)}")          # low T sharpens, high T flattens
rng = np.random.default_rng(42)
draws = [sample_next(logits, temperature=1.0, top_p=0.8, rng=rng) for _ in range(1000)]
print("top_p=0.8 picks:", sorted(set(draws)))   # the tail tokens never appear
