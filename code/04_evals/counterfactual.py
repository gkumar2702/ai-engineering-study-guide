"""Estimate how a new routing policy would have performed, using only logs from the old one.
Compares a naive average, inverse propensity scoring (IPS) and self-normalised IPS (SNIPS)
with the true value, which is known here because the tickets are simulated.

Run: python counterfactual.py
Needs: pip install numpy
"""
import math

import numpy as np

ACTIONS = ("small", "large", "human")
SHARE = {"simple": 0.70, "hard": 0.30}                       # ticket mix
RESOLVED = {"simple": {"small": 0.90, "large": 0.92, "human": 0.95},     # P(resolved | ticket, route)
            "hard":   {"small": 0.35, "large": 0.60, "human": 0.85}}

# The policy that produced the logs. It picks at random with these probabilities (the propensities).
OLD = {"simple": {"small": 0.80, "large": 0.20, "human": 0.00},
       "hard":   {"small": 0.18, "large": 0.80, "human": 0.02}}

ALWAYS_LARGE = {t: {"small": 0.0, "large": 1.0, "human": 0.0} for t in SHARE}
HARD_TO_HUMAN = {"simple": {"small": 1.0, "large": 0.0, "human": 0.0},
                 "hard":   {"small": 0.0, "large": 0.0, "human": 1.0}}
ALL_TO_HUMAN = {t: {"small": 0.0, "large": 0.0, "human": 1.0} for t in SHARE}


def true_value(policy) -> float:
    """Expected resolution rate if the policy ran. Never available with real logs."""
    return sum(SHARE[t] * policy[t][a] * RESOLVED[t][a] for t in SHARE for a in ACTIONS)


def simulate_logs(policy, n: int, seed: int) -> list[tuple]:
    """One row per ticket: (ticket type, route taken, propensity of that route, resolved 0/1)."""
    rng = np.random.default_rng(seed)
    logs = []
    for ticket in rng.choice(list(SHARE), size=n, p=list(SHARE.values())):
        action = rng.choice(ACTIONS, p=[policy[ticket][a] for a in ACTIONS])
        reward = int(rng.random() < RESOLVED[ticket][action])
        logs.append((str(ticket), str(action), policy[ticket][action], reward))
    return logs


def check_support(new, old) -> None:
    """Every route the new policy can take must have had some chance under the old one.
    The rows can't show this: a route that was never taken leaves no row behind."""
    for t in new:
        for a, p in new[t].items():
            if p > 0 and old[t].get(a, 0) == 0:
                raise ValueError(f"no support: the old policy never sends {t} tickets to {a}")


def rewards(logs):
    return np.array([r for *_, r in logs], dtype=float)


def importance_weights(logs, new):
    """P(route | ticket) under the new policy, divided by the logged propensity."""
    return np.array([new[t][a] / p for t, a, p, _ in logs])


def naive_average(logs, new) -> float:
    """Mean outcome of the rows where the old policy did what the new one would do."""
    match = np.array([new[t][a] for t, a, *_ in logs])
    return float((match * rewards(logs)).sum() / match.sum())


def ips(logs, new, old, clip: float = math.inf):
    """Mean of weight x reward, with its standard error. A finite clip caps the weights."""
    check_support(new, old)
    x = np.minimum(importance_weights(logs, new), clip) * rewards(logs)
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))


def snips(logs, new, old):
    """Weighted mean: divide by the sum of the weights instead of n. Delta-method standard error."""
    check_support(new, old)
    w, r = importance_weights(logs, new), rewards(logs)
    v = (w * r).sum() / w.sum()
    return float(v), float(math.sqrt((w ** 2 * (r - v) ** 2).sum()) / w.sum())


def effective_sample_size(w) -> float:
    return float(w.sum() ** 2 / (w ** 2).sum())


if __name__ == "__main__":
    logs = simulate_logs(OLD, n=20_000, seed=0)
    print(f"{len(logs):,} logged tickets, old policy resolved {rewards(logs).mean():.3f} "
          f"(true value {true_value(OLD):.3f})")
    for name, new in (("always large", ALWAYS_LARGE), ("hard tickets to a human", HARD_TO_HUMAN)):
        w = importance_weights(logs, new)
        print(f"\nNew policy: {name}")
        print(f"  true value      {true_value(new):.3f}")
        print(f"  naive average   {naive_average(logs, new):.3f}")
        for label, (v, se) in (("IPS", ips(logs, new, OLD)), ("SNIPS", snips(logs, new, OLD)),
                               ("IPS, clip 10", ips(logs, new, OLD, clip=10))):
            print(f"  {label:<15} {v:.3f}  95% CI [{v - 1.96 * se:.3f}, {v + 1.96 * se:.3f}]")
        print(f"  weights: mean {w.mean():.3f}, max {w.max():.2f}, "
              f"effective sample size {effective_sample_size(w):,.0f}")

    print("\nNew policy: every ticket to a human")
    try:
        ips(logs, ALL_TO_HUMAN, OLD)
    except ValueError as e:
        print(f"  ValueError: {e}")
    w = importance_weights(logs, ALL_TO_HUMAN)
    print(f"  without the check: IPS {(w * rewards(logs)).mean():.3f}, true value "
          f"{true_value(ALL_TO_HUMAN):.3f}, mean weight {w.mean():.3f}")
