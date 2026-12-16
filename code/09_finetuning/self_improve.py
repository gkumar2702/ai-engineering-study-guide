"""A model that improves by training on its own checked solutions.

This is the loop behind STaR, rejection-sampling fine-tuning and expert iteration,
and the idea behind reinforcement learning from verifiable rewards: sample several
solutions, keep the ones a checker accepts, train on them, repeat.

Task: start at 1 and reach a target number T in at most 8 moves, where each move is
+1, x2 or x3. A solution is correct only if it lands exactly on T. The "model" is a
small policy network that picks the next move from the current state. It starts
untrained, so its first solutions are mostly random.

Three ways to choose what the model trains on each round:
  verifier:  keep solutions that land exactly on T (a checker, like unit tests)
  lenient:   keep solutions a lenient judge accepts: within 15% of T
  no filter: keep every solution the model produced (training on its own outputs)
Targets 2-150 are split: two thirds for training, one third held out for evaluation.
"""
import math
import random

import torch
import torch.nn as nn

MOVES = [lambda v: v + 1, lambda v: v * 2, lambda v: v * 3]
MAX_STEPS = 8


def features(v, target, steps_left):
    """What the policy sees: how far it is from the target and the steps left, and for
    each move, whether the new value stays at or below the target, divides the target,
    or leaves a gap small enough to close with +1 moves."""
    x = [v / target, math.log(target / v) / math.log(150), steps_left / MAX_STEPS]
    for move in MOVES:
        w = move(v)
        x += [float(w <= target), float(target % w == 0), float(target - w <= steps_left - 1)]
    return x


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(12, 64), nn.Tanh(), nn.Linear(64, 3))

    def forward(self, x):
        return self.net(x)


def rollout(policy, target, rng):
    """One sampled solution: (states, moves, final value)."""
    v, states, moves = 1, [], []
    for step in range(MAX_STEPS):
        if v >= target:
            break
        x = features(v, target, MAX_STEPS - step)
        with torch.no_grad():
            probs = torch.softmax(policy(torch.tensor([x])), -1)[0].tolist()
        m = rng.choices(range(3), weights=probs)[0]
        states.append(x)
        moves.append(m)
        v = MOVES[m](v)
    return states, moves, v


def accept(rule, final, target):
    if rule == "verifier":
        return final == target
    if rule == "lenient":
        return abs(final - target) <= 0.15 * target
    return True                                    # "no filter"


def success_rate(policy, targets, rng, samples=8):
    hits = sum(rollout(policy, t, rng)[2] == t for t in targets for _ in range(samples))
    return hits / (len(targets) * samples)


def lenient_rate(policy, targets, rng, samples=8):
    hits = sum(accept("lenient", rollout(policy, t, rng)[2], t)
               for t in targets for _ in range(samples))
    return hits / (len(targets) * samples)


def train(policy, data, epochs=150):
    opt = torch.optim.Adam(policy.parameters(), lr=1e-2)
    x = torch.tensor([s for s, _ in data])
    y = torch.tensor([m for _, m in data])
    for _ in range(epochs):
        loss = nn.functional.cross_entropy(policy(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()


def run(rule, rounds=6, samples=16, seed=0):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    targets = list(range(2, 151))
    random.Random(1).shuffle(targets)
    train_t, test_t = targets[:100], targets[100:]
    policy = Policy()
    history = [(success_rate(policy, test_t, rng), lenient_rate(policy, test_t, rng), 0)]
    data = []                                       # kept examples accumulate across rounds
    for _ in range(rounds):
        for t in train_t:
            for _ in range(samples):
                states, moves, final = rollout(policy, t, rng)
                if accept(rule, final, t):
                    data += list(zip(states, moves))
        if data:
            train(policy, data)
        history.append((success_rate(policy, test_t, rng), lenient_rate(policy, test_t, rng), len(data)))
    return history


if __name__ == "__main__":
    results = {rule: run(rule) for rule in ["verifier", "lenient", "no filter"]}
    print("Held-out targets: share of sampled solutions that are exactly right")
    print("(in brackets: share the lenient judge would accept)\n")
    print(f"{'round':<7}" + "".join(f"{r:>20}" for r in results))
    for i in range(len(results["verifier"])):
        row = "".join(f"{h[i][0]:>11.0%} ({h[i][1]:>4.0%})  " for h in results.values())
        print(f"{i:<7}{row}")
    print("\nTraining examples kept over all rounds:",
          ", ".join(f"{r} {h[-1][2]:,}" for r, h in results.items()))
