"""Evaluate model-routing policies on labelled queries: always cheap, always strong, a keyword
rule, and a k-nearest-neighbour router on sentence embeddings (leave-one-out). Reports how
many hard queries each policy sends to the cheap model and the cost relative to always strong.

The 32 labels (does this query need the strong model?) are hand-written for the example;
in practice they come from running both models and grading the answers.
Run: python router_eval.py
Needs: pip install numpy sentence-transformers
"""
import re

import numpy as np
from sentence_transformers import SentenceTransformer

EASY = ["where is my order A1234", "how do I reset my password", "what are your opening hours",
        "do you ship to Canada", "how long do refunds take", "change the email on my account",
        "what does error E1042 mean", "cancel my order A5521", "is there a student discount",
        "how do I download my invoice", "track the parcel for order A7781", "what payment methods do you accept",
        "can I change my delivery address", "explain what the tracking status in transit means",
        "why can't I log in", "update my phone number"]
HARD = ["I was charged twice and one refund failed, what happened and what will you do",
        "my order arrived damaged after the 30 day window, am I still covered under warranty",
        "write a formal complaint summarizing my three failed deliveries",
        "which plan is cheaper for a team of 40 with 10 part-time users",
        "the invoice total does not match the sum of the line items, find the mistake",
        "I paid for a gift card in euros, how will a refund in dollars be calculated",
        "my business account was suspended, list the steps to appeal and the documents I need",
        "draft a reply to a customer who is threatening legal action over a late refund",
        "compare the laptop warranty with the extended protection plan",
        "my subscription renewed at a higher price without notice, is that allowed under my contract",
        "translate your return policy into Spanish and keep the legal terms exact",
        "summarize this 20 message conversation and tell me what was promised",
        "explain why my refund was declined", "I want to dispute a charge",
        "calculate the prorated refund if I cancel the annual plan after 4 months",
        "split delivery across three addresses for two orders with different dates"]
QUERIES = EASY + HARD
NEEDS_STRONG = np.array([False] * len(EASY) + [True] * len(HARD))
CHEAP_COST = 0.05          # Haiku 5.5 cost per request relative to Sonnet 5.5 (from capacity.py: 0.00023 / 0.00444)


def keyword_rule(q: str) -> bool:
    return len(q) > 300 or bool(re.search(r"\b(why|compare|dispute|contract|explain)\b", q.lower()))


def knn_scores(k: int = 5) -> np.ndarray:
    """Share of the k most similar labelled queries (excluding the query itself) that needed the strong model."""
    vecs = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").encode(QUERIES, normalize_embeddings=True)
    sims = vecs @ vecs.T
    np.fill_diagonal(sims, -1)                       # leave one out
    neighbours = np.argsort(-sims, axis=1)[:, :k]
    return NEEDS_STRONG[neighbours].mean(axis=1)


def report(name: str, to_strong: np.ndarray) -> None:
    missed = int((NEEDS_STRONG & ~to_strong).sum())          # hard queries answered by the cheap model
    wasted = int((~NEEDS_STRONG & to_strong).sum())          # easy queries sent to the strong model
    adequate = 1 - missed / len(QUERIES)
    cost = (to_strong.sum() + CHEAP_COST * (~to_strong).sum()) / len(QUERIES)
    print(f"  {name:<28} to strong {to_strong.mean():5.0%}   hard sent to cheap {missed:>2}/16   "
          f"easy sent to strong {wasted:>2}/16   adequate {adequate:5.0%}   cost {cost:5.0%}")


if __name__ == "__main__":
    print("Policy                         (cost relative to sending everything to the strong model)")
    report("always cheap", np.zeros(len(QUERIES), bool))
    report("always strong", np.ones(len(QUERIES), bool))
    report("keyword rule", np.array([keyword_rule(q) for q in QUERIES]))
    report("length rule (> 55 chars)", np.array([len(q) > 55 for q in QUERIES]))
    scores = knn_scores()
    for t in (0.2, 0.4, 0.6, 0.8):
        report(f"kNN router, threshold {t}", scores >= t)
    rule = np.array([keyword_rule(q) for q in QUERIES])
    print("Keyword rule mistakes:")
    for q, s, need in zip(QUERIES, rule, NEEDS_STRONG):
        if s != need:
            print(f"  {'sent to strong, easy' if s else 'sent to cheap, hard'}: {q}")
