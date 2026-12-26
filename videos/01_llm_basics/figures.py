"""Numbers shown on screen, computed with the study guide's own code."""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "code/01_llm_basics"))
with contextlib.redirect_stdout(io.StringIO()):      # the scripts print when imported
    from attention import attention, softmax
    from bpe import text as BPE_TEXT, train_bpe

TOKENS = ["The", "river", "bank", "was", "very"]


def attention_example() -> dict:
    """Follow the query for "bank". The vectors are picked by hand to keep the arithmetic small."""
    K = np.array([[0, 1, 1, 0], [2, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [0, 2, 1, 1]], float)
    V = np.array([[0, 0], [1, 0], [0.5, 0.5], [0, 0.1], [0.1, 0]])      # (water, money)
    Q = np.tile([2, 0, 1, 1], (5, 1)).astype(float)                     # only the row for "bank" is used
    row = TOKENS.index("bank")
    out, w = attention(Q, K, V, causal=True)
    scores = Q[row] @ K.T
    return {"tokens": TOKENS, "q": Q[row].tolist(), "K": K.tolist(), "V": V.tolist(), "row": row,
            "scores": scores.tolist(), "scaled": (scores / np.sqrt(K.shape[1])).tolist(),
            "weights": w[row].tolist(), "exp": np.exp(scores / 2).tolist(), "no_mask": attention(Q, K, V, causal=False)[1][row].tolist(), "out": out[row].tolist()}


def bpe_curve(n: int = 10) -> dict:
    """Tokens left after each merge, and what each merge joined."""
    merges, _ = train_bpe(BPE_TEXT, n)
    names = {i: chr(i) for i in range(256)}
    steps = []
    for (a, b), new in merges.items():
        names[new] = names[a] + names[b]
        steps.append([names[a], names[b]])
    counts = [len(BPE_TEXT.encode())] + [len(train_bpe(BPE_TEXT, k)[1]) for k in range(1, n + 1)]
    return {"steps": steps, "counts": counts}


def rope_example() -> list:
    """Score of a query at position m and a key at position n, for tokens 3 and 7 positions apart."""
    q, k = np.array([1.0, 0.4, 0.3, 0.8]), np.array([0.7, 0.6, 0.9, 0.2])
    theta = np.array([1.0, 0.1])                                        # one speed per pair of numbers

    def rotate(x, pos):
        x = x.reshape(-1, 2)
        c, s = np.cos(pos * theta), np.sin(pos * theta)
        return np.stack([x[:, 0] * c - x[:, 1] * s, x[:, 0] * s + x[:, 1] * c], 1).ravel()
    return [{"m": m, "n": n, "dot": float(rotate(q, m) @ rotate(k, n))} for d in (3, 7) for n in range(0, 101, 5) for m in [n + d]]


def softmax_scaling() -> dict:
    """Largest softmax weight for one random query against 10 random keys, mean of 2,000 trials."""
    rng, dims, raw, scaled = np.random.default_rng(0), [2, 4, 8, 16, 32, 64, 128, 256], [], []
    for d in dims:
        q, k = rng.normal(size=(2000, 1, d)), rng.normal(size=(2000, 10, d))
        s = (q * k).sum(-1)
        raw.append(float(softmax(s).max(-1).mean()))
        scaled.append(float(softmax(s / np.sqrt(d)).max(-1).mean()))
    return {"dims": dims, "raw": raw, "scaled": scaled}


# Llama 3 8B in fp16 on one H100 SXM (80 GB, 3.35 TB/s, 989 TFLOPS peak for 16-bit numbers)
WEIGHTS, KV_TOKEN, BANDWIDTH, OPS = 8.03e9 * 2, 2 * 32 * 8 * 128 * 2, 3.35e12, 989e12


def parameters() -> dict:
    """Where the parameters of Llama 3 8B are (sizes from its config; the small norm vectors are left out)."""
    d, ff, layers, kv, vocab = 4096, 14336, 32, 1024, 128256
    return {"Feed-forward": layers * 3 * d * ff, "Attention": layers * (2 * d * d + 2 * d * kv),
            "Embedding table": vocab * d, "Output layer": vocab * d}


def serving() -> dict:
    """Upper bounds from memory bandwidth alone: each step reads the weights and every request's cache."""
    def rate(batch, context):
        return batch * BANDWIDTH / (WEIGHTS + batch * context * KV_TOKEN)
    batch = [1, 2, 4, 8, 16, 24, 32, 40, 48, 59]
    return {"kv_per_token": KV_TOKEN, "weights_gb": WEIGHTS / 1e9, "step_ms": WEIGHTS / BANDWIDTH * 1e3,
            "one_request": BANDWIDTH / WEIGHTS, "batch": batch,
            "calc_ms": 2 * 8.03e9 / OPS * 1e3, "equal_at": (WEIGHTS / BANDWIDTH) / (2 * 8.03e9 / OPS),   # one multiply and one add per weight
            "each_8k": [rate(b, 8192) / b for b in (1, 32)], "fit_16k": int((80e9 - WEIGHTS) // (16384 * KV_TOKEN)),
            "rate_1k": [rate(b, 1024) for b in batch], "rate_8k": [rate(b, 8192) for b in batch],
            "fit_8k": int((80e9 - WEIGHTS) // (8192 * KV_TOKEN)),
            "context": [0, 8192, 32768, 65536, 98304, 131072],
            "cache_gb": [c * KV_TOKEN / 1e9 for c in [0, 8192, 32768, 65536, 98304, 131072]]}


def chat(turns: int = 20, question: int = 100, answer: int = 300) -> dict:
    """Input tokens sent in total when every turn sends the whole history again."""
    sent = [0]
    for t in range(turns):
        sent.append(sent[-1] + t * (question + answer) + question)
    return {"sent": sent, "typed": [question * t for t in range(turns + 1)]}


def cost() -> dict:
    """50,000 requests a day, 2,000 input and 300 output tokens. Claude prices per million tokens, 26 Dec 2026."""
    n, tin, tout, cached, think = 50_000, 2_000, 300, 1_500, 700

    def day(pin, pout, pread=None):
        reads = cached if pread else 0
        return n * ((tin - reads) * pin + reads * (pread or 0) + tout * pout) / 1e6
    return {"input_day": n * tin * 2 / 1e6, "output_day": n * tout * 10 / 1e6,
            "month": {"plain": 30 * day(2, 10), "cache": 30 * day(2, 10, 0.10), "batch": 30 * day(1, 5), "small": 30 * day(0.10, 0.50)},
            "thinking_month": 30 * n * think * 10 / 1e6,
            "output_token_share": tout / (tin + tout), "output_cost_share": tout * 10 / (tin * 2 + tout * 10)}


FIGURES = {"attention": attention_example(), "bpe": bpe_curve(), "rope": rope_example(), "scaling": softmax_scaling(),
           "serving": serving(), "parameters": parameters(), "chat": chat(), "cost": cost(),
           "model": json.loads(Path(__file__).with_name("model_figures.json").read_text())}

if __name__ == "__main__":
    print(json.dumps(FIGURES, indent=1))
