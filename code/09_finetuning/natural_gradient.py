"""Gradient descent and natural gradient descent fitting a normal distribution, in two different units.

Parameters: the mean and the log of the standard deviation. Loss: average negative log-likelihood.
"""
import numpy as np


def gradient(mean, log_sd, x):
    var = np.exp(2 * log_sd)
    return np.array([(mean - x.mean()) / var, 1 - ((x - mean) ** 2).mean() / var])


def fisher(log_sd):
    """Fisher information of a normal distribution for (mean, log sd)."""
    return np.diag([np.exp(-2 * log_sd), 2.0])


def fit(x, start_mean, start_sd, lr, natural, max_steps=100_000):
    """Return the number of steps until both parameters are within 1% of the best fit, or None."""
    theta = np.array([start_mean, np.log(start_sd)])
    for step in range(1, max_steps + 1):
        g = gradient(*theta, x)
        if natural:
            g = np.linalg.solve(fisher(theta[1]), g)
        theta = theta - lr * g
        if not np.isfinite(theta).all():
            return None
        if abs(theta[0] - x.mean()) < 0.01 * x.std() and abs(np.exp(theta[1]) / x.std() - 1) < 0.01:
            return step
    return None


heights_m = np.random.default_rng(0).normal(1.70, 0.10, 1_000)
UNITS = {"metres": 1, "centimetres": 100}

if __name__ == "__main__":
    print(f"{'':14s}{'gradient descent':>18s}{'natural gradient':>18s}   (steps, learning rate 0.1)")
    for unit, k in UNITS.items():
        steps = [fit(heights_m * k, 1.5 * k, 0.2 * k, 0.1, natural) for natural in (False, True)]
        print(f"{unit:14s}" + "".join(f"{s if s else 'did not converge':>18}" for s in steps))
