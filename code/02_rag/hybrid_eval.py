"""Compare BM25, dense, hybrid (RRF) and hybrid + cross-encoder reranking on a small labelled set.

Run: python hybrid_eval.py
Needs: pip install numpy sentence-transformers
"""
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

from bm25 import BM25
from corpus import DOCS, QRELS
from metrics import ndcg_at_k, recall_at_k, reciprocal_rank

ids, texts = list(DOCS), list(DOCS.values())
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
doc_vecs = embedder.encode(texts, normalize_embeddings=True)
bm25 = BM25(texts)


def rank_dense(q: str) -> list[str]:
    s = doc_vecs @ embedder.encode(q, normalize_embeddings=True)   # cosine similarity
    return [ids[i] for i in np.argsort(-s)]


def rank_bm25(q: str) -> list[str]:
    s = np.array(bm25.scores(q))
    # BM25 only returns docs that share at least one term with the query
    return [ids[i] for i in np.argsort(-s, kind="stable") if s[i] > 0]


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion: score(d) = sum of 1 / (k + rank). Uses ranks only,
    so BM25 scores and cosine scores never need to be put on the same scale."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for r, d in enumerate(ranking, start=1):
            scores[d] = scores.get(d, 0) + 1 / (k + r)
    return sorted(scores, key=scores.get, reverse=True)


def rerank(q: str, candidates: list[str], top_n: int = 5) -> list[str]:
    """A cross-encoder reads query and document together: slower, more accurate.
    Run it only on the top candidates from the first stage."""
    pool = candidates[:top_n]
    s = reranker.predict([(q, DOCS[d]) for d in pool])
    return [pool[i] for i in np.argsort(-s)] + candidates[top_n:]


def hybrid_search(q: str, k: int = 3) -> list[str]:
    """BM25 + dense, fused with RRF, then the top 5 reranked by the cross-encoder."""
    return rerank(q, rrf([rank_bm25(q), rank_dense(q)]))[:k]


def evaluate() -> None:
    systems = {
        "BM25": rank_bm25,
        "Dense": rank_dense,
        "Hybrid (RRF)": lambda q: rrf([rank_bm25(q), rank_dense(q)]),
        "Hybrid + rerank": lambda q: rerank(q, rrf([rank_bm25(q), rank_dense(q)])),
    }
    print(f"{'system':<16} Recall@1  Recall@3  MRR    nDCG@3")
    for name, fn in systems.items():
        r1 = r3 = mrr = nd = 0.0
        for q, grades in QRELS.items():
            ranked, rel = fn(q), set(grades)
            r1 += recall_at_k(ranked, rel, 1)
            r3 += recall_at_k(ranked, rel, 3)
            mrr += reciprocal_rank(ranked, rel)
            nd += ndcg_at_k(ranked, grades, 3)
        n = len(QRELS)
        print(f"{name:<16} {r1/n:.3f}     {r3/n:.3f}     {mrr/n:.3f}  {nd/n:.3f}")


if __name__ == "__main__":
    evaluate()
