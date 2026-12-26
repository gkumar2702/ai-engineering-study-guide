"""Real output for the graphs: the guide's code with all-MiniLM-L6-v2 and ms-marco-MiniLM-L-6-v2 (both Apache 2.0).

Writes model_figures.json. Run with a Python that has sentence-transformers: python model_figures.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "code/02_rag"))
import hybrid_eval as H
from heading_chunking import HANDBOOK, QUERIES, fixed_size_chunks, heading_chunks
from metrics import ndcg_at_k, recall_at_k, reciprocal_rank

emb = lambda t: H.embedder.encode(t, normalize_embeddings=True)
fused = lambda q: H.rrf([H.rank_bm25(q), H.rank_dense(q)])
ASK = "how long until I get my money back"
qs = list(H.QRELS)

out = {"docs": H.DOCS, "dense": {}, "bm25": {}, "rerank": {}, "ranks": {}}
for q in qs + ["what does E1044 mean"]:
    s = H.doc_vecs @ emb(q)
    out["dense"][q] = [[H.ids[i], round(float(s[i]), 3)] for i in np.argsort(-s)]
    b = np.array(H.bm25.scores(q))
    out["bm25"][q] = [[H.ids[i], round(float(b[i]), 2)] for i in np.argsort(-b, kind="stable")]
    pool = fused(q)[:5]
    r = H.reranker.predict([(q, H.DOCS[d]) for d in pool], show_progress_bar=False)
    out["rerank"][q] = {"pool": pool, "scores": [round(float(x), 2) for x in r]}

systems = {"BM25": H.rank_bm25, "Dense": H.rank_dense, "Hybrid": fused, "Hybrid + rerank": lambda q: H.rerank(q, fused(q))}
out["eval"] = {n: {"R1": np.mean([recall_at_k(f(q), set(g), 1) for q, g in H.QRELS.items()]), "R3": np.mean([recall_at_k(f(q), set(g), 3) for q, g in H.QRELS.items()]),
                   "MRR": np.mean([reciprocal_rank(f(q), set(g)) for q, g in H.QRELS.items()]), "nDCG3": np.mean([ndcg_at_k(f(q), g, 3) for q, g in H.QRELS.items()])} for n, f in systems.items()}
out["ranks"] = {q: {n: (f(q).index(max(g, key=g.get)) + 1 if max(g, key=g.get) in f(q) else None) for n, f in systems.items()} for q, g in H.QRELS.items()}

# map: the 13 articles and 3 questions in two dimensions (principal components of the articles)
mean = H.doc_vecs.mean(0)
_, sv, vt = np.linalg.svd(H.doc_vecs - mean, full_matrices=False)
out["map"] = {"docs": {i: ((v - mean) @ vt[:2].T).round(3).tolist() for i, v in zip(H.ids, H.doc_vecs)},
              "queries": {q: ((emb(q) - mean) @ vt[:2].T).round(3).tolist() for q in [ASK, "my parcel came broken", "error E1044 at checkout"]},
              "kept": float((sv[:2] ** 2).sum() / (sv ** 2).sum())}

# the same sentence, embedded with and without its heading path
sent = "The money goes back to the original payment method. It usually arrives in 5 to 7 business days, and card issuers can take up to 10."
q = QUERIES[0][0]
out["prefix"] = {"q": q, "plain": float(emb(sent) @ emb(q)), "with": float(emb("Help centre > Refunds: " + sent) @ emb(q))}
hits = {}
for name, ch in {"fixed": fixed_size_chunks(HANDBOOK), "heading": heading_chunks(HANDBOOK)}.items():
    from bm25 import BM25
    b, v = BM25(ch), emb(ch)
    hits[name] = {"chunks": ch, "bm25": [a in ch[int(np.argmax(b.scores(x)))] for x, a in QUERIES], "dense": [a in ch[int(np.argmax(v @ emb(x)))] for x, a in QUERIES]}
out["chunking"] = {"queries": QUERIES, **hits}

swap = H.DOCS["e1044"]
out["swap"] = float(emb(swap) @ emb(swap.replace("E1044", "E1042")))       # same article, only the code changed
out["follow_up"] = {x: H.hybrid_search(x) for x in ("And with a gift card?", "How long do refunds take for orders paid with a gift card?")}

GIFT = "How long do refunds take, and what if I paid with a gift card?"
out["answer"] = {"q": GIFT, "top": H.hybrid_search(GIFT, 3), "none_q": "Do you ship to Antarctica?", "none_top": H.hybrid_search("Do you ship to Antarctica?", 3)}

# timing on this laptop's CPU, median of 20
def ms(f, n=20):
    t = []
    for _ in range(n):
        a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
    return float(np.median(t) * 1e3)
H.embedder.to("cpu"); H.reranker.model.to("cpu")
big = np.random.default_rng(0).normal(size=(100_000, 384)).astype("float32"); v = big[0]
pairs = [(ASK, d) for d in H.texts * 4][:50]
ms(lambda: H.reranker.predict(pairs, show_progress_bar=False), 2)
out["time_ms"] = {"embed": ms(lambda: H.embedder.encode(ASK)), "dot_100k": ms(lambda: big @ v), "rerank_50": ms(lambda: H.reranker.predict(pairs, show_progress_bar=False), 10)}
Path(__file__).with_name("model_figures.json").write_text(json.dumps(out, indent=1))
