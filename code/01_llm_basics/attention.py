import numpy as np

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)   # subtract max for numerical stability
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

def attention(Q, K, V, causal=True):
    """Q, K, V: (seq, d_k). Returns (seq, d_k) and the attention weights."""
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)            # (seq, seq) similarity of each query to each key
    if causal:                                 # token t may only look at tokens <= t
        mask = np.triu(np.ones_like(scores, dtype=bool), k=1)
        scores = np.where(mask, -np.inf, scores)
    weights = softmax(scores)                  # each row sums to 1
    return weights @ V, weights

def multi_head_attention(X, Wq, Wk, Wv, Wo, n_heads):
    """X: (seq, d_model). W*: (d_model, d_model)."""
    seq, d_model = X.shape
    d_head = d_model // n_heads
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    heads = []
    for h in range(n_heads):                   # each head attends in its own subspace
        s = slice(h * d_head, (h + 1) * d_head)
        out, _ = attention(Q[:, s], K[:, s], V[:, s])
        heads.append(out)
    return np.concatenate(heads, axis=-1) @ Wo # concat heads, project back

rng = np.random.default_rng(0)
seq, d_model, n_heads = 5, 16, 4
X = rng.normal(size=(seq, d_model))
W = [rng.normal(size=(d_model, d_model)) / np.sqrt(d_model) for _ in range(4)]
out = multi_head_attention(X, *W, n_heads=n_heads)
_, w = attention(X, X, X)
print(out.shape)                    # (5, 16)
print(np.round(w[1], 2))            # row 1 attends only to tokens 0 and 1
