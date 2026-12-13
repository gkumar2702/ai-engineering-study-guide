"""Exact and semantic caching for LLM answers, with a threshold sweep on labelled query pairs
and an entity guard that stops near-duplicate queries (E1042 vs E1043) from sharing an answer.

Run: python semantic_cache.py
Needs: pip install numpy sentence-transformers
"""
import hashlib
import re
import time

import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def normalize(q: str) -> str:
    return " ".join(re.findall(r"[a-z0-9$]+", q.lower()))


def entities(q: str) -> set[str]:
    """Tokens that change the answer if they change: order ids, error codes, amounts, numbers."""
    return set(re.findall(r"\b[a-z]\d{3,}\b|\$?\d+(?:\.\d+)?", q.lower()))


class SemanticCache:
    def __init__(self, threshold: float = 0.85, ttl_s: float = 3600, entity_guard: bool = True):
        self.threshold, self.ttl, self.guard = threshold, ttl_s, entity_guard
        self.exact: dict[str, tuple[str, float]] = {}            # hash of normalized query -> (answer, time)
        self.queries: list[str] = []
        self.answers: list[str] = []
        self.times: list[float] = []
        self.vecs = np.empty((0, 384), dtype="float32")
        self.stats = {"exact": 0, "semantic": 0, "miss": 0}

    def get(self, q: str, now: float | None = None):
        now = time.time() if now is None else now
        key = hashlib.sha256(normalize(q).encode()).hexdigest()
        if key in self.exact and now - self.exact[key][1] < self.ttl:
            self.stats["exact"] += 1
            return self.exact[key][0], "exact", 1.0
        if self.queries:
            sims = self.vecs @ model.encode(q, normalize_embeddings=True)
            for i in np.argsort(-sims)[:5]:                 # best candidates first
                if sims[i] < self.threshold:
                    break
                fresh = now - self.times[i] < self.ttl
                same_entities = not self.guard or entities(q) == entities(self.queries[i])
                if fresh and same_entities:
                    self.stats["semantic"] += 1
                    return self.answers[i], f"semantic (matched {self.queries[i]!r})", float(sims[i])
        self.stats["miss"] += 1
        expired = key in self.exact and now - self.exact[key][1] >= self.ttl
        return None, "miss (expired)" if expired else "miss", None

    def put(self, q: str, answer: str, now: float | None = None) -> None:
        now = time.time() if now is None else now
        self.exact[hashlib.sha256(normalize(q).encode()).hexdigest()] = (answer, now)
        self.queries.append(q); self.answers.append(answer); self.times.append(now)
        self.vecs = np.vstack([self.vecs, model.encode([q], normalize_embeddings=True)])


# (cached query, new query, should the cached answer be reused?)
PAIRS = [
    ("how long do refunds take", "how many days until I get my refund", True),
    ("how do I reset my password", "I forgot my password, what do I do", True),
    ("can I cancel my order", "is it possible to cancel an order I placed", True),
    ("what does error E1042 mean", "what is error code E1042", True),
    ("do you ship internationally", "can you deliver to other countries", True),
    ("how long does standard shipping take", "when will my standard delivery arrive", True),
    ("can I return an ebook", "are e-books refundable", True),
    ("what is the warranty on electronics", "how long is the electronics warranty", True),
    ("what does error E1042 mean", "what does error E1043 mean", False),
    ("refund status for order A100", "refund status for order A101", False),
    ("how long does standard shipping take", "how long does express shipping take", False),
    ("can I cancel my order", "can I cancel my subscription", False),
    ("how do I reset my password", "how do I change my email address", False),
    ("is shipping free over $50", "is shipping free over $100", False),
    ("can I return an ebook", "can I return a book", False),
    ("what is the warranty on electronics", "what is the warranty on furniture", False),
]


def sweep(guard: bool) -> None:
    a = model.encode([p[0] for p in PAIRS], normalize_embeddings=True)
    b = model.encode([p[1] for p in PAIRS], normalize_embeddings=True)
    sims = (a * b).sum(axis=1)
    same = np.array([p[2] for p in PAIRS])
    ok = np.array([not guard or entities(p[0]) == entities(p[1]) for p in PAIRS])
    print(f"  entity guard {'on ' if guard else 'off'}: threshold  hit rate (should hit)  false hits (should miss)")
    for t in (0.60, 0.70, 0.80, 0.90):
        hit = (sims >= t) & ok
        print(f"                    {t:.2f}       {hit[same].mean():.2f} ({hit[same].sum()}/{same.sum()})"
              f"             {hit[~same].mean():.2f} ({hit[~same].sum()}/{(~same).sum()})")
    return sims


if __name__ == "__main__":
    print("1) Cosine similarity of each pair:")
    sims = sweep(guard=False)
    for (q1, q2, same), s in zip(PAIRS, sims):
        print(f"  {s:.2f}  {'reuse' if same else 'MISS '}  {q1!r} -> {q2!r}")
    print("2) Same sweep with the entity guard:")
    sweep(guard=True)

    print("3) Cache in use (threshold 0.80, guard on, TTL 1 hour):")
    cache = SemanticCache(threshold=0.80, ttl_s=3600)
    t0 = 1_000_000.0
    cache.put("what does error E1042 mean", "Your bank declined the payment; try another card.", now=t0)
    cache.put("how long do refunds take", "5 to 7 business days.", now=t0)
    for q, t in [("What does error E1042 mean?", t0 + 10), ("what is error code E1042", t0 + 20),
                 ("what does error E1043 mean", t0 + 30), ("how many days until I get my refund", t0 + 40),
                 ("how long do refunds take", t0 + 7200)]:
        ans, how, s = cache.get(q, now=t)
        print(f"  {q!r:<40} -> {how}{'' if s is None else f', sim {s:.2f}'}")
    print("  stats:", cache.stats)
