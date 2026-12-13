"""Releasing a new model or prompt safely: a staged canary with automatic rollback, and drift monitoring.

Canary: traffic moves to the new version in stages (1%, 5%, 25%, 50%). At each stage the bad-outcome rate
(failed tasks, thumbs down, guardrail blocks) of the canary is compared with the current version using a
one-sided two-proportion z-test. Roll back if the canary is significantly worse; promote at the end only if
the difference is shown to be below a margin (non-inferiority).
Drift: the population stability index (PSI) compares this week's inputs with a reference week.
Run: python release.py
"""
import numpy as np

STAGES = (0.01, 0.05, 0.25, 0.50)
REQUESTS_PER_STAGE = 100_000          # total traffic during each stage
Z_ROLLBACK = 2.33                     # one-sided p < 0.01
MARGIN = 0.005                        # promote only if canary is at most 0.5 points worse (upper 99% bound)


def z_worse(bad_new, n_new, bad_old, n_old) -> float:
    p_new, p_old = bad_new / n_new, bad_old / n_old
    pooled = (bad_new + bad_old) / (n_new + n_old)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_new + 1 / n_old))
    return (p_new - p_old) / se if se > 0 else 0.0


def upper_bound_diff(bad_new, n_new, bad_old, n_old, z: float = 2.33) -> float:
    p_new, p_old = bad_new / n_new, bad_old / n_old
    se = np.sqrt(p_new * (1 - p_new) / n_new + p_old * (1 - p_old) / n_old)
    return p_new - p_old + z * se


def run_canary(p_old: float, p_new: float, rng) -> tuple[str, int]:
    """Returns the decision ('rolled back at 5%', 'promoted', 'held at 50% ...') and requests the canary served."""
    bad_new = n_new = bad_old = n_old = 0
    for share in STAGES:
        n_c = int(REQUESTS_PER_STAGE * share)
        n_b = REQUESTS_PER_STAGE - n_c
        bad_new += rng.binomial(n_c, p_new)
        n_new += n_c
        bad_old += rng.binomial(n_b, p_old)
        n_old += n_b
        if z_worse(bad_new, n_new, bad_old, n_old) > Z_ROLLBACK:
            return f"rolled back at {share:.0%}", n_new
    if upper_bound_diff(bad_new, n_new, bad_old, n_old) < MARGIN:
        return "promoted", n_new
    return "held at 50% for more data", n_new


def psi(reference, current, bins) -> float:
    """Population stability index: sum over bins of (cur - ref) * ln(cur / ref)."""
    ref = np.histogram(reference, bins)[0] / len(reference)
    cur = np.histogram(current, bins)[0] / len(current)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_categories(reference: list[str], current: list[str]) -> float:
    cats = sorted(set(reference) | set(current))
    ref = np.array([reference.count(c) for c in cats]) / len(reference)
    cur = np.array([current.count(c) for c in cats]) / len(current)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def label(v: float) -> str:
    return "stable" if v < 0.1 else "moderate shift: investigate" if v < 0.25 else "large shift: alert"


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    base = 0.040
    print(f"Canary: baseline bad-outcome rate {base:.1%}, stages {', '.join(f'{s:.0%}' for s in STAGES)}, "
          f"{REQUESTS_PER_STAGE:,} requests per stage; counts out of 500 simulated releases\n")
    for name, p_new in [("same quality", 0.040), ("slightly worse (+0.5 pt)", 0.045),
                        ("worse (+1 pt)", 0.050), ("much worse (+4 pt)", 0.080)]:
        outcomes, served = {}, []
        for _ in range(500):
            decision, n_canary = run_canary(base, p_new, rng)
            outcomes[decision] = outcomes.get(decision, 0) + 1
            served.append(n_canary)
        summary = ", ".join(f"{k} {v}" for k, v in sorted(outcomes.items(), key=lambda kv: -kv[1]))
        extra = np.median(served) * (p_new - base)
        print(f"  {name:<26} {summary}")
        print(f"  {'':<26} median canary requests {np.median(served):,.0f}, extra bad outcomes {extra:,.0f}")
    ref_len = rng.lognormal(np.log(400), 0.6, 20_000)
    bins = np.quantile(ref_len, np.linspace(0, 1, 11))
    bins[0], bins[-1] = 0, np.inf
    topics = ["orders"] * 50 + ["refunds"] * 25 + ["account"] * 15 + ["other"] * 10
    print("\nDrift (PSI against the reference week; < 0.1 stable, 0.1-0.25 moderate, > 0.25 large):")
    for name, lengths, cats in [
        ("next week, same traffic", rng.lognormal(np.log(400), 0.6, 20_000), topics),
        ("prompts 30% longer", rng.lognormal(np.log(520), 0.6, 20_000), topics),
        ("new product launch", rng.lognormal(np.log(400), 0.6, 20_000),
         ["orders"] * 35 + ["refunds"] * 20 + ["account"] * 10 + ["other"] * 10 + ["warranty"] * 25)]:
        a, b = psi(ref_len, lengths, bins), psi_categories(topics, cats)
        print(f"  {name:<26} prompt length {a:5.3f} ({label(a)}); topics {b:5.3f} ({label(b)})")
