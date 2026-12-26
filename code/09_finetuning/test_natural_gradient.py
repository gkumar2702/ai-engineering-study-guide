import numpy as np
from natural_gradient import fisher, fit, gradient, heights_m


def test_natural_gradient_takes_the_same_steps_in_any_unit():
    steps = {fit(heights_m * k, 1.5 * k, 0.2 * k, 0.1, natural=True) for k in (0.01, 1, 100)}
    assert len(steps) == 1 and None not in steps


def test_gradient_descent_depends_on_the_unit():
    steps = [fit(heights_m * k, 1.5 * k, 0.2 * k, 0.1, natural=False) for k in (1, 100)]
    assert steps[0] != steps[1]


def test_gradient_matches_finite_differences():
    def loss(t):
        return t[1] + ((heights_m - t[0]) ** 2).mean() / (2 * np.exp(2 * t[1]))
    t, h = np.array([1.5, np.log(0.2)]), 1e-6
    numeric = [(loss(t + h * e) - loss(t - h * e)) / (2 * h) for e in np.eye(2)]
    assert np.allclose(gradient(*t, heights_m), numeric, rtol=1e-5)


def test_fisher_matches_the_average_outer_product_of_scores():
    x = np.random.default_rng(1).normal(3, 2, 400_000)       # data drawn from the model itself
    scores = np.stack([(x - 3) / 4, ((x - 3) ** 2) / 4 - 1])
    assert np.allclose(scores @ scores.T / len(x), fisher(np.log(2)), atol=0.02)
