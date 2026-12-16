"""Tests for the AI-builds-AI samples: pytest -q test_ai_builds_ai.py"""
import numpy as np

import auto_research as ar
import judge_overoptimization as jo
import model_collapse as mc
import self_improve as si


def test_checker_rules():
    assert si.accept("verifier", 60, 60) and not si.accept("verifier", 61, 60)
    assert si.accept("lenient", 66, 60) and not si.accept("lenient", 70, 60)
    assert si.accept("no filter", 1, 60)


def test_training_on_verified_solutions_beats_training_on_everything():
    verified = si.run("verifier", rounds=2, samples=8)
    unfiltered = si.run("no filter", rounds=2, samples=8)
    assert verified[-1][0] > verified[0][0] + 0.10        # at least 10 points better than untrained
    assert verified[-1][0] > unfiltered[-1][0] + 0.10


def test_best_of_n_against_a_biased_judge_rises_then_falls():
    rng = np.random.default_rng(1)
    true = {}
    for n in (1, 8, 256):
        t, j, p = jo.candidates(rng, 4000, n)
        true[n] = jo.best_of_n(j, t, p)[0]           # true quality of the judge's pick
    assert true[8] > true[1] and true[256] < true[8]


def test_length_control_estimates_the_bias_and_keeps_improving():
    rng = np.random.default_rng(2)
    slope = jo.estimate_length_bias(rng)
    assert abs(slope - (jo.PAD_JUDGE - jo.PAD_TRUE)) < 0.1
    t, j, p = jo.candidates(rng, 4000, 256)
    assert jo.best_of_n(j - slope * p, t, p)[0] > jo.best_of_n(j, t, p)[0] + 1


def test_replacing_data_loses_rare_words_and_accumulating_does_not():
    replace, top_p, accumulate = (mc.run(m)[-1][0] for m in ("replace", "replace, top-p", "accumulate"))
    assert top_p < replace < accumulate
    assert accumulate > 0.95


def test_pack_with_best_fit_weights_matches_best_fit():
    items = [60, 50, 30, 40, 20, 70, 10]
    # Best Fit: 60->A(40) 50->B(50) 30->A(10) 40->B(10) 20->C(80) 70->C(10) 10->A(0)
    assert ar.pack(items, [1, 0, 0, 0, 0, 0]) == 3
    assert ar.first_fit([60, 50, 30, 40]) == 2


def test_search_never_gets_worse_on_its_training_set():
    train = ar.instances(3, seed=5, size=200)
    (score, _), log = ar.search(train, generations=5, children=6)
    start = ar.excess(lambda it: ar.pack(it, [1, 0, 0, 0, 0, 0]), train)
    assert score <= start and log == sorted(log, reverse=True)
