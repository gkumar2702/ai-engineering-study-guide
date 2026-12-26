"""HNSW against exact search on simulated vectors (FAISS). Writes index_figures.json."""
import json
import time
from pathlib import Path

import faiss
import numpy as np

faiss.omp_set_num_threads(1)
N, D, K, NQ = 50_000, 128, 10, 200
rng = np.random.default_rng(0)
centres = rng.normal(size=(500, D))                          # groups, as in real embeddings
x = centres[rng.integers(500, size=N + NQ)] + 0.9 * rng.normal(size=(N + NQ, D))
x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype("float32")
docs, queries = x[:N], x[N:]
flat = faiss.IndexFlatIP(D); flat.add(docs)
t = time.perf_counter(); truth = flat.search(queries, K)[1]; flat_ms = (time.perf_counter() - t) / NQ * 1e3
rows = []
faiss.omp_set_num_threads(4)
index = faiss.IndexHNSWFlat(D, 16, faiss.METRIC_INNER_PRODUCT); index.hnsw.efConstruction = 100; index.add(docs)
faiss.omp_set_num_threads(1)
for ef in (10, 20, 40, 80, 160, 320):
    index.hnsw.efSearch = ef
    faiss.cvar.hnsw_stats.reset()
    t = time.perf_counter(); got = index.search(queries, K)[1]; dt = (time.perf_counter() - t) / NQ * 1e3
    rows.append({"ef": ef, "recall": float(np.mean([len(set(a) & set(b)) / K for a, b in zip(got, truth)])), "compared": faiss.cvar.hnsw_stats.ndis / NQ, "ms": dt})
out = {"n": N, "dim": D, "flat_ms": flat_ms, "hnsw": rows}
Path(__file__).with_name("index_figures.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
