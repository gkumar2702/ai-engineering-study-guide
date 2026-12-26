"""Numbers shown on screen, computed with the study guide's own code."""
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "code/02_rag"))
from bm25 import BM25, tokenize
from corpus import DOCS, QRELS
from metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank

NAMES = {"refund": "Refund rule", "digital": "Digital products", "timeline": "Refund timeline", "giftcard": "Gift cards", "shipping": "Shipping times",
         "damaged": "Damaged items", "e1042": "Error E1042", "password": "Password", "cancel": "Cancelling", "warranty": "Warranty",
         "e2210": "Error E2210", "e1043": "Error E1043", "e1044": "Error E1044"}
M = json.loads((HERE / "model_figures.json").read_text())


def bm25_parts(q: str = "error E1044 at checkout") -> dict:
    """What each word of the question adds to the score of each article."""
    b, ids = BM25(list(DOCS.values())), list(DOCS)
    parts = {t: dict(zip(ids, b.scores(t))) for t in tokenize(q) if any(b.scores(t))}
    total = dict(zip(ids, b.scores(q)))
    assert all(abs(sum(p[i] for p in parts.values()) - total[i]) < 1e-9 for i in ids)
    return {"parts": parts, "total": total, "idf": {t: b.idf[t] for t in parts}, "df": {t: sum(t in tf for tf in b.tfs) for t in parts},
            "tf_curve": [[f, f * (b.k1 + 1) / (f + b.k1)] for f in range(0, 11)]}


def rrf(q: str = "error E1044 at checkout") -> dict:
    lists = {"BM25": [d for d, s in M["bm25"][q] if s > 0], "Dense": [d for d, _ in M["dense"][q]]}
    score = {d: sum(1 / (60 + r.index(d) + 1) for r in lists.values() if d in r) for d in DOCS}
    top = sorted(score, key=score.get, reverse=True)
    assert top[:5] == M["rerank"][q]["pool"]                      # same order as rrf() in the guide's code
    return {"lists": {k: v[:4] for k, v in lists.items()}, "top": [[d, score[d]] for d in top[:4]]}


def metrics() -> dict:
    ranked, grades = ["X", "A", "Y", "B", "Z"], {"A": 2, "B": 1}
    gain = {d: 2 ** g - 1 for d, g in grades.items()}
    return {"R3": recall_at_k(ranked, set(grades), 3), "P3": precision_at_k(ranked, set(grades), 3), "RR": reciprocal_rank(ranked, set(grades)),
            "discount": [math.log2(i + 1) for i in range(1, 6)], "dcg": 3 / math.log2(3) + 1 / math.log2(5), "idcg": 3 + 1 / math.log2(3),
            "gain": gain, "ndcg": ndcg_at_k(ranked, grades, 5)}


def replies() -> dict:
    """Real replies of a small model: invented answers (labelled by hand) and citations in the required form."""
    a = json.loads((HERE / "answer_figures.json").read_text()); rules = a["replies"]["rules"]
    refused = sum(rules[q].startswith("I don't know based on the help articles") for q in a["cant"])
    assert refused == 10 - len(a["labels"]["invented_with_rules"])
    return {"cant": a["cant"], "can": a["can"], "invented": a["labels"]["invented_without_rules"], "refused": refused,
            "cited": [q for q in a["can"] if re.search(r"\[\d\]", rules[q])]}


FIGURES = {"docs": DOCS, "names": NAMES, "qrels": QRELS, "model": M, "review": json.loads((HERE / "review_figures.json").read_text()), "replies": replies(), "index": json.loads((HERE / "index_figures.json").read_text()),
           "bm25": bm25_parts(), "rrf": rrf(), "metrics": metrics(),
           "margin": [[n, 100 * 1.96 * math.sqrt(0.8 * 0.2 / n)] for n in (50, 75, 100, 150, 200, 300, 400, 500, 700, 1000)],
           "empty": [[k, 100 * 0.99 ** k] for k in range(0, 201, 10)],
           "cost": {"all": 500_000 * 2 / 1e6, "cached": 500_000 * 0.10 / 1e6, "rag": 3_000 * 2 / 1e6, "write": 500_000 * 2.5 / 1e6}}

if __name__ == "__main__":
    print(json.dumps({k: v for k, v in FIGURES.items() if k not in ("docs", "model", "qrels")}, indent=1))
