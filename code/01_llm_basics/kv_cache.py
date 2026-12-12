import numpy as np

rng = np.random.default_rng(1)
d = 8
Wq, Wk, Wv = (rng.normal(size=(d, d)) for _ in range(3))
tokens = rng.normal(size=(6, d))               # embeddings of 6 tokens

def attend(q, K, V):
    s = K @ q / np.sqrt(d)
    w = np.exp(s - s.max()); w /= w.sum()
    return w @ V

# Without a cache: at every step recompute K and V for the whole prefix -> O(n^2) projections
no_cache = []
for t in range(len(tokens)):
    prefix = tokens[: t + 1]
    no_cache.append(attend(tokens[t] @ Wq, prefix @ Wk, prefix @ Wv))

# With a cache: compute K and V for the new token only, append, reuse the rest -> O(n)
K_cache, V_cache, cached = [], [], []
for t in range(len(tokens)):
    K_cache.append(tokens[t] @ Wk); V_cache.append(tokens[t] @ Wv)
    cached.append(attend(tokens[t] @ Wq, np.array(K_cache), np.array(V_cache)))

print("same outputs:", np.allclose(no_cache, cached))
