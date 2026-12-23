"""Run with  pytest -q test_counterfactual.py"""
import copy
import math

import numpy as np
import pytest

from counterfactual import (ACTIONS, ALL_TO_HUMAN, ALWAYS_LARGE, HARD_TO_HUMAN, OLD, RESOLVED, SHARE,
                            check_support, importance_weights, ips, naive_average, simulate_logs,
                            snips, true_value)

NEW_POLICIES = [ALWAYS_LARGE, HARD_TO_HUMAN]
SEEDS = range(20)


def exact_sd(new, old, clip=math.inf):
    """Standard deviation of one weight x reward term, from the known probabilities. No sampling."""
    cells = [(SHARE[t] * old[t][a] * RESOLVED[t][a], min(new[t][a] / old[t][a], clip))
             for t in SHARE for a in ACTIONS if old[t][a] > 0]
    mean = sum(p * w for p, w in cells)
    return mean, math.sqrt(sum(p * w ** 2 for p, w in cells) - mean ** 2)


@pytest.mark.parametrize("new", NEW_POLICIES)
def test_ips_and_snips_recover_the_true_value(new):
    n = 5_000
    logs = [simulate_logs(OLD, n, seed) for seed in SEEDS]
    mean, sd = exact_sd(new, OLD)
    assert mean == pytest.approx(true_value(new))                # IPS is unbiased, by arithmetic
    tolerance = 4 * sd / math.sqrt(n * len(SEEDS))               # four standard errors of the average
    assert abs(np.mean([ips(l, new, OLD)[0] for l in logs]) - true_value(new)) < tolerance
    assert abs(np.mean([snips(l, new, OLD)[0] for l in logs]) - true_value(new)) < tolerance


def test_naive_average_is_biased_and_reverses_the_decision():
    assert true_value(ALWAYS_LARGE) > true_value(OLD)
    for seed in SEEDS:                                           # wrong for every seed, not on average
        naive = naive_average(simulate_logs(OLD, 5_000, seed), ALWAYS_LARGE)
        assert naive < true_value(ALWAYS_LARGE) - 0.05
        assert naive < true_value(OLD)


def test_action_the_old_policy_never_took_raises():
    logs = simulate_logs(OLD, 5_000, seed=0)
    for estimator in (ips, snips):
        with pytest.raises(ValueError, match="simple tickets to human"):
            estimator(logs, ALL_TO_HUMAN, OLD)
    assert importance_weights(logs, ALL_TO_HUMAN).mean() < 0.6   # should be near 1; the gap is the warning
    for new in NEW_POLICIES:
        check_support(new, OLD)


def test_rare_actions_give_high_variance():
    common = copy.deepcopy(OLD)
    common["hard"] = {"small": 0.18, "large": 0.62, "human": 0.20}       # only the logging rate changes
    sd_rare, sd_common = exact_sd(HARD_TO_HUMAN, OLD)[1], exact_sd(HARD_TO_HUMAN, common)[1]
    assert sd_rare > 3 * sd_common                               # exact, so no seed can change it
    spread = [np.std([ips(simulate_logs(p, 1_000, s), HARD_TO_HUMAN, p)[0] for s in range(200)])
              for p in (OLD, common)]
    assert spread[0] > 2 * spread[1]                             # and the simulation agrees


def test_clipping_lowers_variance_and_adds_downward_bias():
    mean, sd = exact_sd(HARD_TO_HUMAN, OLD, clip=10)
    assert sd < exact_sd(HARD_TO_HUMAN, OLD)[1]
    assert mean < true_value(HARD_TO_HUMAN) - 0.15
    estimates = [ips(simulate_logs(OLD, 5_000, s), HARD_TO_HUMAN, OLD, clip=10)[0] for s in SEEDS]
    assert abs(np.mean(estimates) - mean) < 4 * sd / math.sqrt(5_000 * len(SEEDS))


def test_same_policy_returns_the_logged_average():
    logs = simulate_logs(OLD, 5_000, seed=0)
    logged = np.mean([r for *_, r in logs])
    assert ips(logs, OLD, OLD)[0] == pytest.approx(logged)
    assert snips(logs, OLD, OLD)[0] == pytest.approx(logged)
