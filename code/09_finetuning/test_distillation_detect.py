from distillation_detect import (simulate, features, robust_z, skeleton, detect,
                                 outlier_signals, score)

LOGS, TRUTH, PAYMENT = simulate()
FEATS = features(LOGS)

def test_robust_z_ignores_a_few_outliers():
    z = robust_z([10, 11, 9, 10, 12, 10, 1000])
    assert abs(z[0]) < 1 and z[-1] > 100

def test_skeleton_maps_slot_variants_to_one_template():
    a = skeleton("You are an expert software engineer. Solve task 123 about bug and api.")
    b = skeleton("You are an expert software engineer. Solve task 98765 about python and refactor.")
    assert a == b

def test_ci_pipeline_is_not_flagged_without_reasoning_requests():
    hits = outlier_signals(FEATS)
    assert all("cot_share" not in hits[f"ci-bot{k}"] for k in range(3))
    assert all(len(hits[f"ci-bot{k}"]) >= 3 for k in range(3))   # but looks odd on 3 signals

def test_payment_expansion_finds_the_graders_with_no_false_positives():
    any3, expanded = detect(FEATS, PAYMENT)
    graders = {a for a in TRUTH if int(a[4:]) % 4 == 0}
    assert not graders & any3
    tp, fp, precision, recall = score(expanded, TRUTH)
    assert (tp, fp) == (40, 0)
