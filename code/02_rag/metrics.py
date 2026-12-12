import math

def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Share of all relevant docs that appear in the top k."""
    return len(set(ranked[:k]) & relevant) / len(relevant)

def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Share of the top k that is relevant."""
    return len(set(ranked[:k]) & relevant) / k

def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant doc (0 if none). MRR = mean over queries."""
    for i, d in enumerate(ranked, start=1):
        if d in relevant:
            return 1 / i
    return 0.0

def ndcg_at_k(ranked: list[str], grades: dict[str, int], k: int) -> float:
    """Graded relevance, discounted by log2(rank + 1), divided by the best possible DCG."""
    dcg = sum((2 ** grades.get(d, 0) - 1) / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1))
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0

if __name__ == "__main__":
    # Worked example: one query, relevant docs A (grade 2) and B (grade 1)
    ranked = ["X", "A", "Y", "B", "Z"]
    grades = {"A": 2, "B": 1}
    rel = set(grades)
    print("Recall@3   ", recall_at_k(ranked, rel, 3))
    print("Precision@3", round(precision_at_k(ranked, rel, 3), 3))
    print("RR         ", reciprocal_rank(ranked, rel))
    print("nDCG@5     ", round(ndcg_at_k(ranked, grades, 5), 3))
