"""Statistics for eval results: confidence intervals, comparing two versions on the same tasks,
pass@k and pass^k, and correcting a judge's pass rate for its measured error rates.

Run: python stats.py
Needs: pip install numpy
"""
import math

import numpy as np


def mean_ci(scores, z: float = 1.96):
    """Mean score with a 95% confidence interval from the standard error.
    scores: one value per task (0/1 for pass/fail, or a graded score)."""
    x = np.asarray(scores, dtype=float)
    se = x.std(ddof=1) / math.sqrt(len(x))
    return x.mean(), (x.mean() - z * se, x.mean() + z * se)


def bootstrap_ci(scores, n_boot: int = 10_000, seed: int = 0):
    """Resample tasks with replacement and take the 2.5th and 97.5th percentiles of the mean.
    No normality assumption; useful for small sets and for metrics such as nDCG."""
    x = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return x.mean(), (lo, hi)


def paired_diff(a, b, z: float = 1.96):
    """Version b minus version a on the same tasks. Working on per-task differences removes the
    task-difficulty variation both versions share, so the interval is narrower than comparing
    two separate intervals."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    se = d.std(ddof=1) / math.sqrt(len(d))
    return d.mean(), (d.mean() - z * se, d.mean() + z * se)


def mcnemar_exact(a, b):
    """Exact two-sided McNemar test for paired pass/fail results.
    Only tasks where the two versions disagree carry information."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    fixed = int((~a & b).sum())    # failed under a, passes under b
    broken = int((a & ~b).sum())   # passed under a, fails under b
    n = fixed + broken
    if n == 0:
        return fixed, broken, 1.0
    tail = sum(math.comb(n, i) for i in range(min(fixed, broken) + 1)) / 2 ** n
    return fixed, broken, min(1.0, 2 * tail)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (Chen et al., 2021): from n trials with c successes, the chance that
    at least one of k trials drawn without replacement passes."""
    if n - c < k:
        return 1.0
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """pass^k (tau-bench): the chance that all k trials drawn from the n pass."""
    return math.comb(c, k) / math.comb(n, k)


def corrected_pass_rate(observed: float, tpr: float, tnr: float) -> float:
    """Estimate the true pass rate from a judge's observed pass rate.
    tpr = P(judge PASS | human PASS), tnr = P(judge FAIL | human FAIL), both measured on
    human-labelled data. observed = tpr * true + (1 - tnr) * (1 - true); solve for true."""
    if tpr + tnr <= 1:
        raise ValueError("Judge is no better than chance; the rate cannot be corrected.")
    return min(1.0, max(0.0, (observed + tnr - 1) / (tpr + tnr - 1)))


if __name__ == "__main__":
    print("1) How wide is the interval? 80% pass rate at different set sizes:")
    for n in (50, 200, 1000):
        scores = [1] * int(0.8 * n) + [0] * (n - int(0.8 * n))
        m, (lo, hi) = mean_ci(scores)
        print(f"  n={n:<5} pass rate {m:.2f}, 95% CI [{lo:.3f}, {hi:.3f}] (+/-{(hi - lo) / 2 * 100:.1f} points)")

    print("2) Prompt v1 vs v2 on the same 300 tasks (simulated results):")
    rng = np.random.default_rng(7)
    n = 300
    difficulty = rng.uniform(size=n)                       # shared by both versions
    v1 = (difficulty + rng.normal(0, 0.08, n) < 0.75).astype(int)
    v2 = (difficulty + rng.normal(0, 0.08, n) < 0.80).astype(int)
    for name, v in (("v1", v1), ("v2", v2)):
        m, (lo, hi) = mean_ci(v)
        print(f"  {name}: {m:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    d, (lo, hi) = paired_diff(v1, v2)
    print(f"  paired difference v2 - v1: {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    fixed, broken, p = mcnemar_exact(v1, v2)
    print(f"  McNemar: {fixed} tasks fixed, {broken} broken, p = {p:.4f}")
    m, (lo, hi) = bootstrap_ci(v2)
    print(f"  bootstrap CI for v2: [{lo:.3f}, {hi:.3f}]")

    print("3) One task run n=10 times, c=7 passes:")
    print(f"  pass@1 = {pass_at_k(10, 7, 1):.3f}   pass@3 = {pass_at_k(10, 7, 3):.3f}   "
          f"pass^3 = {pass_hat_k(10, 7, 3):.3f}   (0.7^3 = {0.7 ** 3:.3f})")

    print("4) A lenient judge: TPR 0.98, TNR 0.60, reports 90% pass on production traffic:")
    print(f"  corrected pass rate = {corrected_pass_rate(0.90, 0.98, 0.60):.3f}")
