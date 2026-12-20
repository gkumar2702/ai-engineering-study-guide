"""GRPO advantages, and why tasks the model always or never solves teach it nothing.

GRPO samples a group of G answers per task, scores each with the environment's reward,
and gives every answer an advantage relative to its own group:
    advantage_i = (r_i - mean(r)) / std(r)
If every answer in the group gets the same reward (all solved or all failed), every
advantage is zero and the task adds nothing to the gradient. The rollouts spent on it
are wasted. DAPO's "dynamic sampling" (Yu et al., 2025) keeps sampling until the batch is
full of groups whose accuracy is strictly between 0 and 1.

The environment is the puzzle from self_improve.py (9.12.8): reach a target from 1 in at
most 8 moves of +1, x2 or x3; reward 1 if the final value equals the target, else 0. The
policy is the same small network. Each update is one on-policy policy-gradient step, so
GRPO's probability ratio is 1 and its clipping never applies; there is no KL penalty.

Three ways to pick the tasks for each batch, all given the same rollout budget:
  uniform:          16 tasks drawn at random from the training targets
  dynamic sampling: keep drawing tasks until 16 groups have mixed rewards; groups with
                    all-equal rewards are discarded but their rollouts still count
  skip solved/unsolved: draw from tasks whose most recent group had mixed rewards, or
                    which haven't been tried for 10 steps (the model changes, so a task it
                    never solved may become learnable)
"""
import random

import torch

import self_improve as si

G = 8                 # answers per task
BATCH = 16            # groups per update
BUDGET = 9600         # rollouts per training run
CHECKPOINTS = [0, 1600, 3200, 4800, 6400, 8000, 9600]


def advantages(rewards, scale=True):
    r = torch.tensor(rewards, dtype=torch.float)
    a = r - r.mean()
    return a / (r.std() + 1e-4) if scale else a


def sample_group(policy, target, rng):
    group = [si.rollout(policy, target, rng) for _ in range(G)]
    rewards = [float(final == target) for _, _, final in group]
    return group, rewards


def update(policy, opt, batch):
    """One policy-gradient step on a list of (group, rewards)."""
    states, moves, weights = [], [], []
    for group, rewards in batch:
        for (s, m, _), a in zip(group, advantages(rewards).tolist()):
            states += s
            moves += m
            weights += [a] * len(m)
    if not states:
        return
    logp = torch.log_softmax(policy(torch.tensor(states)), -1)
    chosen = logp[torch.arange(len(moves)), torch.tensor(moves)]
    loss = -(chosen * torch.tensor(weights)).sum() / (len(batch) * G)
    opt.zero_grad()
    loss.backward()
    opt.step()


def train(strategy, seed, budget=BUDGET, max_updates=None, lr=3e-3):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    targets = list(range(2, 151))
    random.Random(1).shuffle(targets)
    train_t, test_t = targets[:100], targets[100:]
    policy = si.Policy()
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    used, wasted, step = 0, 0, 0
    last_mixed = {t: True for t in train_t}       # assume every task is informative at first
    last_tried = {t: -10**9 for t in train_t}
    curve = [si.success_rate(policy, test_t, rng)]
    next_cp = 1
    while used < budget and (max_updates is None or step < max_updates):
        batch = []
        if strategy == "uniform":
            for t in rng.sample(train_t, BATCH):
                group, rewards = sample_group(policy, t, rng)
                used += G
                wasted += G * (len(set(rewards)) == 1)
                batch.append((group, rewards))
        elif strategy == "dynamic sampling":
            while len(batch) < BATCH and used < budget:
                t = rng.choice(train_t)
                group, rewards = sample_group(policy, t, rng)
                used += G
                if len(set(rewards)) == 1:
                    wasted += G
                else:
                    batch.append((group, rewards))
        else:                                       # skip solved/unsolved
            pool = [t for t in train_t if last_mixed[t] or step - last_tried[t] >= 10]
            for t in rng.sample(pool, min(BATCH, len(pool))):
                group, rewards = sample_group(policy, t, rng)
                used += G
                last_tried[t], last_mixed[t] = step, len(set(rewards)) > 1
                wasted += G * (not last_mixed[t])
                batch.append((group, rewards))
        update(policy, opt, batch)
        step += 1
        while next_cp < len(CHECKPOINTS) and used >= CHECKPOINTS[next_cp]:
            curve.append(si.success_rate(policy, test_t, rng))
            next_cp += 1
    if max_updates is not None:
        curve.append(si.success_rate(policy, test_t, rng))
    return curve, wasted / used, step, used


def group_stats(policy, targets, rng):
    """Share of tasks whose group of G answers is all wrong, mixed, or all right."""
    counts = {"all wrong": 0, "mixed": 0, "all right": 0}
    for t in targets:
        _, rewards = sample_group(policy, t, rng)
        k = sum(rewards)
        counts["all wrong" if k == 0 else "all right" if k == G else "mixed"] += 1
    return {k: v / len(targets) for k, v in counts.items()}


if __name__ == "__main__":
    print("1. Advantages in a group of 8 (with std scaling / without, as in Dr. GRPO)")
    for rewards in ([1] * 8, [0] * 8, [1] + [0] * 7, [1] * 4 + [0] * 4, [1] * 7 + [0]):
        a, b = advantages(rewards), advantages(rewards, scale=False)
        print(f"   {sum(rewards)} of 8 right: right answers {a.max():+.2f} / {b.max():+.2f}, "
              f"wrong answers {a.min():+.2f} / {b.min():+.2f}")

    seeds = [0, 1, 2, 3, 4]
    strategies = ["uniform", "dynamic sampling", "skip solved/unsolved"]
    results = {s: [train(s, seed) for seed in seeds] for s in strategies}

    targets = list(range(2, 151))
    random.Random(1).shuffle(targets)
    torch.manual_seed(0)
    print("\n2. Groups of 8 answers on the 100 training targets")
    print("   untrained policy:   ", {k: f"{v:.0%}" for k, v in
                                       group_stats(si.Policy(), targets[:100], random.Random(0)).items()})

    print(f"\n3. Held-out accuracy by rollouts used (mean of {len(seeds)} seeds, {BUDGET:,} rollouts each)")
    print(f"   {'rollouts':<10}" + "".join(f"{s:>22}" for s in strategies))
    for i, cp in enumerate(CHECKPOINTS):
        row = "".join(f"{sum(r[0][i] for r in results[s]) / len(seeds):>22.0%}" for s in strategies)
        print(f"   {cp:<10,}{row}")
    print(f"   {'wasted':<10}" + "".join(
        f"{sum(r[1] for r in results[s]) / len(seeds):>22.0%}" for s in strategies))
    print(f"   {'updates':<10}" + "".join(
        f"{sum(r[2] for r in results[s]) / len(seeds):>22.0f}" for s in strategies))
    print("   (wasted = share of rollouts in groups where every answer got the same reward)")

    updates = 75
    # Cap the rollouts: if the policy collapses so that every group gets the same reward,
    # dynamic sampling would otherwise keep sampling forever.
    same_updates = {s: [train(s, seed, budget=60_000, max_updates=updates) for seed in seeds]
                    for s in strategies}
    print(f"\n4. The same {updates} updates for each (mean of {len(seeds)} seeds)")
    print(f"   {'':<10}" + "".join(f"{s:>22}" for s in strategies))
    print(f"   {'accuracy':<10}" + "".join(
        f"{sum(r[0][-1] for r in same_updates[s]) / len(seeds):>22.0%}" for s in strategies))
    print(f"   {'rollouts':<10}" + "".join(
        f"{sum(r[3] for r in same_updates[s]) / len(seeds):>22,.0f}" for s in strategies))
