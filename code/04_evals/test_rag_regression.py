"""Regression gate for the topic 2 retriever: CI fails when retrieval quality drops below
the thresholds in gate.json, or when a must-pass query loses its answer from the top 3.

Run:  pytest -q test_rag_regression.py
      RETRIEVER=bm25 pytest -q test_rag_regression.py    # a weaker retriever: the gate fails
Needs: pip install pytest numpy sentence-transformers
"""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_rag"))
import hybrid_eval as he                      # noqa: E402  (loads the embedder and reranker)
from corpus import QRELS                      # noqa: E402
from metrics import recall_at_k, reciprocal_rank  # noqa: E402

SYSTEMS = {
    "hybrid_rerank": lambda q: he.rerank(q, he.rrf([he.rank_bm25(q), he.rank_dense(q)])),
    "hybrid": lambda q: he.rrf([he.rank_bm25(q), he.rank_dense(q)]),
    "dense": he.rank_dense,
    "bm25": he.rank_bm25,
}
GATE = json.loads((Path(__file__).parent / "gate.json").read_text())
SYSTEM = os.environ.get("RETRIEVER", "hybrid_rerank")


@pytest.fixture(scope="module")
def rankings() -> dict[str, list[str]]:
    search = SYSTEMS[SYSTEM]
    return {q: search(q) for q in QRELS}      # run the system once, check it many ways


def test_mean_recall_at_3(rankings):
    score = sum(recall_at_k(rankings[q], set(g), 3) for q, g in QRELS.items()) / len(QRELS)
    assert score >= GATE["recall@3_min"], f"{SYSTEM}: Recall@3 {score:.3f} < gate {GATE['recall@3_min']}"


def test_mrr(rankings):
    score = sum(reciprocal_rank(rankings[q], set(g)) for q, g in QRELS.items()) / len(QRELS)
    assert score >= GATE["mrr_min"], f"{SYSTEM}: MRR {score:.3f} < gate {GATE['mrr_min']}"


@pytest.mark.parametrize("query", GATE["must_pass"])
def test_must_pass_query(rankings, query):
    best = max(QRELS[query], key=QRELS[query].get)        # the grade-2 document
    top3 = rankings[query][:3]
    assert best in top3, f"{SYSTEM}: {query!r} expected {best!r} in top 3, got {top3}"
