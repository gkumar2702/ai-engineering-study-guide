"""Optimizing against an AI judge: best-of-n with a judge that likes long answers.

When a model's training data or rewards come from another model (RLAIF, constitutional
AI, self-rewarding models, best-of-n sampling), the judge's errors become targets.
Here each candidate answer has a content quality and an amount of padding. Padding
makes the answer worse for a person but the judge scores it up, the verbosity bias
reported for LLM judges.

  true quality  = content - 0.5 * padding
  judge score   = content + 0.6 * padding + noise

For each prompt we sample n candidates and keep the one the judge scores highest
(best-of-n; RL against the judge pushes the policy the same way). As n grows the
judge score of the winner keeps rising, while its true quality rises and then falls.

Fix: estimate the judge's length bias from 300 answers a person has labelled, and
subtract it (a length-controlled judge, as in AlpacaEval 2.0's length-controlled
win rates).
"""
import numpy as np

PAD_TRUE, PAD_JUDGE, NOISE = -0.5, 0.6, 0.5


def candidates(rng, n_prompts, n):
    content = rng.normal(0, 1, (n_prompts, n))
    padding = rng.exponential(1.0, (n_prompts, n))
    true = content + PAD_TRUE * padding
    judge = content + PAD_JUDGE * padding + rng.normal(0, NOISE, (n_prompts, n))
    return true, judge, padding


def best_of_n(score, true, padding):
    idx = score.argmax(axis=1)
    rows = np.arange(len(idx))
    return true[rows, idx].mean(), score[rows, idx].mean(), padding[rows, idx].mean()


def estimate_length_bias(rng, n_labelled=300):
    """Regress (judge score - human label) on padding for a labelled sample.
    The slope is the bonus the judge gives per unit of padding beyond what people give."""
    true, judge, padding = candidates(rng, n_labelled, 1)
    gap, pad = (judge - true).ravel(), padding.ravel()
    slope, intercept = np.polyfit(pad, gap, 1)
    return slope


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    slope = estimate_length_bias(rng)
    print(f"Length bias estimated from 300 human-labelled answers: {slope:.2f} judge points "
          f"per unit of padding (true value {PAD_JUDGE - PAD_TRUE:.2f})\n")
    print(f"{'n':>5} | {'raw judge: score':>16} {'true':>6} {'padding':>8} | "
          f"{'length-controlled: true':>23} {'padding':>8}")
    for n in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
        true, judge, padding = candidates(rng, 4000, n)
        t_raw, s_raw, p_raw = best_of_n(judge, true, padding)
        t_lc, _, p_lc = best_of_n(judge - slope * padding, true, padding)
        print(f"{n:>5} | {s_raw:>16.2f} {t_raw:>6.2f} {p_raw:>8.2f} | {t_lc:>23.2f} {p_lc:>8.2f}")
