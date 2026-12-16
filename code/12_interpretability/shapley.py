"""Feature attribution for a tabular model: exact Shapley values, permutation importance,
and the correlated-feature problem.

The data are synthetic loan applications where we know the true rule, so we can check
whether each attribution method tells the truth:
    default risk = f(income, debt_ratio, late_payments) + noise
    'age' and 'zip_digit' have no effect.
    'income_copy' is income plus a little noise: a correlated duplicate, as happens when two
    columns record nearly the same thing (salary and declared income).

Exact Shapley values (Shapley 1953; Lundberg and Lee 2017, "SHAP") are computed by
enumerating every subset of features. With 6 features that is 2^6 = 64 subsets per row.
A feature that is "absent" takes values from a background sample ("interventional" SHAP).
"""
import itertools
import math

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

FEATURES = ["income", "debt_ratio", "late_payments", "age", "zip_digit", "income_copy"]


def make_data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    income = rng.normal(0, 1, n)
    debt = rng.normal(0, 1, n)
    late = rng.poisson(1.0, n).astype(float)
    age = rng.normal(0, 1, n)
    zipd = rng.integers(0, 10, n).astype(float)
    income_copy = income + rng.normal(0, 0.05, n)
    logit = -1.0 - 1.2 * income + 1.0 * debt + 0.8 * late + 0.6 * debt * (late > 1)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    X = np.column_stack([income, debt, late, age, zipd, income_copy])
    return X, y


def exact_shapley(predict, x, background):
    """Shapley values of predict(x) relative to the mean prediction on background.
    value(S) = mean over background rows b of predict(x on S, b elsewhere)."""
    d = len(x)
    cache = {}

    def value(subset):
        if subset not in cache:
            data = background.copy()
            idx = list(subset)
            data[:, idx] = x[idx]
            cache[subset] = predict(data).mean()
        return cache[subset]

    phi = np.zeros(d)
    for i in range(d):
        others = [j for j in range(d) if j != i]
        for size in range(d):
            weight = math.factorial(size) * math.factorial(d - size - 1) / math.factorial(d)
            for s in itertools.combinations(others, size):
                phi[i] += weight * (value(tuple(sorted(s + (i,)))) - value(s))
    return phi, value(()), value(tuple(range(d)))


def train(X, y, seed=0):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
    model = GradientBoostingClassifier(random_state=seed).fit(Xtr, ytr)
    return model, Xtr, Xte, ytr, yte


def mean_abs_shap(model, X, background, rows):
    predict = lambda d: model.predict_proba(d)[:, 1]
    return np.mean([np.abs(exact_shapley(predict, X[r], background)[0]) for r in rows], axis=0)


if __name__ == "__main__":
    X, y = make_data()
    model, Xtr, Xte, ytr, yte = train(X, y)
    print(f"Test accuracy: {model.score(Xte, yte):.3f}\n")
    rng = np.random.default_rng(1)
    background = Xtr[rng.choice(len(Xtr), 100, replace=False)]
    predict = lambda d: model.predict_proba(d)[:, 1]

    applicant = np.array([-1.5, 1.2, 3.0, 0.3, 7.0, -1.48])
    phi, base, fx = exact_shapley(predict, applicant, background)
    print("One applicant: why is the predicted default risk high?")
    print(f"  average prediction (base value)  {base:.3f}")
    for name, v, val in sorted(zip(FEATURES, phi, applicant), key=lambda t: -abs(t[1])):
        print(f"  {name:<14} = {val:>5.2f}   {v:+.3f}")
    print(f"  base + sum of contributions      {base + phi.sum():.3f}")
    print(f"  model prediction                 {fx:.3f}   (efficiency: they must match)\n")

    rows = rng.choice(len(Xte), 150, replace=False)
    shap_global = mean_abs_shap(model, Xte, background, rows)
    perm = permutation_importance(model, Xte, yte, n_repeats=10, random_state=0, scoring="roc_auc")
    print("Global importance on the test set")
    print(f"  {'feature':<14}{'mean |SHAP|':>12}{'permutation (AUC drop)':>25}")
    for i in np.argsort(-shap_global):
        print(f"  {FEATURES[i]:<14}{shap_global[i]:>12.3f}{perm.importances_mean[i]:>25.3f}")

    # The correlated-feature problem: drop the duplicate and retrain.
    keep = [0, 1, 2, 3, 4]
    model2 = GradientBoostingClassifier(random_state=0).fit(Xtr[:, keep], ytr)
    shap2 = mean_abs_shap(model2, Xte[:, keep], background[:, keep], rows)
    perm2 = permutation_importance(model2, Xte[:, keep], yte, n_repeats=10, random_state=0, scoring="roc_auc")
    both = shap_global[0] + shap_global[5]
    print("\nIncome's importance, with and without its near-duplicate column")
    print(f"  with income_copy:    SHAP income {shap_global[0]:.3f} + income_copy {shap_global[5]:.3f} = {both:.3f};"
          f"  permutation income {perm.importances_mean[0]:.3f}")
    print(f"  without income_copy: SHAP income {shap2[0]:.3f};  permutation income {perm2.importances_mean[0]:.3f}")
    print(f"  test accuracy without the copy: {model2.score(Xte[:, keep], yte):.3f}")
