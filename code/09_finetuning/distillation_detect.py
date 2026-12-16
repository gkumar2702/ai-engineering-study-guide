"""Flag API accounts that look like a distillation campaign.

Simulated API logs: 300 ordinary accounts, 3 legitimate automation accounts (a
customer's CI pipeline that generates unit tests all day), and one campaign of 40
accounts that share 5 payment methods. The campaign has two roles:
  - collectors (30 accounts): high volume, a few prompt templates with the slots
    changed, two capability areas, and 60% of prompts ask the model to write out its
    reasoning step by step (chain-of-thought training data)
  - graders (10 accounts): ordinary volume, one rubric-grading template, no reasoning
    requests (the model used as a reward model for reinforcement learning)

Four detectors are compared against the ground truth:
  1. volume only, two ways: above the 99th percentile of requests per day, or a
     robust z-score above 3.5 on requests per day
  2. any 3 of 4 behaviour signals (volume, template repetition, reasoning requests,
     narrow topics)
  3. the reasoning-request signal plus 2 others, then expand to every account that
     shares a payment method with a flagged account (the coordination signal)
"""
import math
import random
import re
from collections import Counter, defaultdict
from statistics import median

DAYS = 7
TOPICS = {
    "coding": ["function", "bug", "python", "refactor", "unit test", "api"],
    "agentic": ["tool", "plan", "step", "browser", "file system", "agent"],
    "writing": ["email", "essay", "story", "cover letter", "summary", "blog"],
    "analysis": ["dataset", "trend", "regression", "chart", "forecast", "kpi"],
    "travel": ["trip", "hotel", "flight", "itinerary", "visa", "packing"],
    "health": ["diet", "sleep", "workout", "symptom", "recipe", "habit"],
    "study": ["exam", "chapter", "quiz", "flashcard", "lecture", "notes"],
}
COT_PHRASES = ["write out your reasoning step by step",
               "show the full chain of thought before the answer",
               "reconstruct the internal reasoning behind this answer"]
COT_RE = re.compile(r"reasoning step by step|chain of thought|internal reasoning")

def normal_prompt(rng):
    topic = rng.choice(list(TOPICS))
    words = rng.sample(TOPICS[topic], 2)
    openers = ["Can you help me with", "I need ideas for", "Quick question about",
               "Explain", "What is the best way to handle", "Rewrite my",
               "Give me feedback on", "How do I fix"]
    tail = rng.choice(["", " please", " for work", " in simple words", " with an example"])
    p = f"{rng.choice(openers)} {words[0]} and {words[1]}{tail}"
    if rng.random() < 0.03:                      # ordinary users sometimes ask for steps too
        p += ", " + COT_PHRASES[0]
    return p

CAMPAIGN_TEMPLATES = [
    "You are an expert software engineer. Solve task {n} about {a} and {b}. ",
    "You are an autonomous agent with tools. Complete job {n} using {a} and {b}. ",
    "You are an expert software engineer. Review change {n} touching {a} and {b}. ",
]

def campaign_prompt(rng):
    topic = rng.choice(["coding", "agentic"])
    a, b = rng.sample(TOPICS[topic], 2)
    p = rng.choice(CAMPAIGN_TEMPLATES).format(n=rng.randint(1, 10**6), a=a, b=b)
    if rng.random() < 0.6:
        p += rng.choice(COT_PHRASES)
    return p

def grader_prompt(rng):
    a, b = rng.sample(TOPICS[rng.choice(["coding", "agentic"])], 2)
    return (f"Grade response {rng.randint(1, 10**6)} on {a} and {b} against the rubric: "
            "correctness, completeness, style. Return a score from 1 to 10.")

def automation_prompt(rng):
    a, b = rng.sample(TOPICS["coding"], 2)
    return f"Generate pytest unit tests for module {rng.randint(1, 5000)} covering {a} and {b}."

def simulate(seed=7, n_normal=300, n_campaign=40, n_payment=5):
    rng = random.Random(seed)
    logs, truth, payment = [], set(), {}
    for i in range(n_normal):
        acct = f"user{i:03d}"
        payment[acct] = f"card-u{i:03d}"
        heavy = rng.random() < 0.05               # a few legitimate heavy users
        per_day = rng.randint(150, 400) if heavy else rng.randint(2, 40)
        for d in range(DAYS):
            for _ in range(per_day):
                logs.append((acct, d, rng.randint(0, 1439), normal_prompt(rng)))
    for k in range(3):                            # legitimate CI pipeline
        acct = f"ci-bot{k}"
        payment[acct] = "card-ci"
        for d in range(DAYS):
            for _ in range(rng.randint(300, 500)):
                logs.append((acct, d, rng.randint(0, 1439), automation_prompt(rng)))
    for j in range(n_campaign):
        acct = f"acct{j:03d}"
        truth.add(acct)
        payment[acct] = f"card-c{j % n_payment}"  # 40 accounts, 5 payment methods
        grader = j % 4 == 0                       # 10 graders, 30 collectors
        per_day = rng.randint(20, 40) if grader else rng.randint(300, 600)
        make = grader_prompt if grader else campaign_prompt
        for d in range(DAYS):
            for _ in range(per_day):
                logs.append((acct, d, rng.randint(0, 1439), make(rng)))
    return logs, truth, payment

def skeleton(prompt):
    """The prompt with numbers removed, cut to its first 6 words: a template key."""
    return " ".join(re.sub(r"\d+", "#", prompt).lower().split()[:6])

def topic_of(prompt):
    p = prompt.lower()
    hits = Counter(t for t, kws in TOPICS.items() for k in kws if k in p)
    return hits.most_common(1)[0][0] if hits else "other"

def entropy(counter):
    n = sum(counter.values())
    return -sum(c / n * math.log2(c / n) for c in counter.values())

def features(logs):
    by_acct = defaultdict(list)
    for acct, day, minute, prompt in logs:
        by_acct[acct].append(prompt)
    out = {}
    for acct, prompts in by_acct.items():
        skel = Counter(skeleton(p) for p in prompts)
        top3 = sum(c for _, c in skel.most_common(3))
        out[acct] = {
            "per_day": len(prompts) / DAYS,
            "template_share": top3 / len(prompts),          # how much the top 3 templates cover
            "cot_share": sum(bool(COT_RE.search(p)) for p in prompts) / len(prompts),
            "topic_entropy": entropy(Counter(topic_of(p) for p in prompts)),
        }
    return out

def robust_z(values):
    """(x - median) / (1.4826 * MAD): a z-score that a few outliers can't distort."""
    med = median(values)
    mad = median(abs(v - med) for v in values) or 1e-9
    return [(v - med) / (1.4826 * mad) for v in values]

SIGNALS = [("per_day", 1), ("template_share", 1), ("cot_share", 1), ("topic_entropy", -1)]

def outlier_signals(feats, z_cut=3.5):
    """For each account, the set of signals on which it is an outlier. High is
    suspicious for the first three; low topic entropy (a narrow focus) for the last."""
    accts = sorted(feats)
    hits = {a: set() for a in accts}
    for name, sign in SIGNALS:
        for a, z in zip(accts, robust_z([sign * feats[a][name] for a in accts])):
            if z > z_cut:
                hits[a].add(name)
    return hits

def detect(feats, payment):
    hits = outlier_signals(feats)        # per account: the signals with robust z > 3.5
    any3 = {a for a, h in hits.items() if len(h) >= 3}
    cot_plus2 = {a for a, h in hits.items() if "cot_share" in h and len(h) >= 3}
    cards = defaultdict(set)
    for a, card in payment.items():
        cards[card].add(a)
    expanded = set(cot_plus2)
    for a in cot_plus2:
        expanded |= cards[payment[a]]    # every account sharing a payment method
    return any3, expanded

def score(flagged, truth):
    tp = len(flagged & truth)
    precision = tp / len(flagged) if flagged else 0.0
    return tp, len(flagged) - tp, precision, tp / len(truth)

if __name__ == "__main__":
    logs, truth, payment = simulate()
    feats = features(logs)
    print(f"{len(logs):,} requests from {len(feats)} accounts; {len(truth)} belong to the campaign\n")
    print(f"{'signal (median)':<16}{'others':>10}{'campaign':>10}")
    for name in ["per_day", "template_share", "cot_share", "topic_entropy"]:
        o = median(f[name] for a, f in feats.items() if a not in truth)
        c = median(f[name] for a, f in feats.items() if a in truth)
        print(f"{name:<16}{o:>10.2f}{c:>10.2f}")

    cut = sorted(f["per_day"] for f in feats.values())[int(0.99 * len(feats))]
    volume = {a for a, f in feats.items() if f["per_day"] > cut}
    volume_z = {a for a, h in outlier_signals(feats).items() if "per_day" in h}
    any3, expanded = detect(feats, payment)
    print(f"\n{'detector':<36}{'caught':>7}{'false +':>9}{'precision':>11}{'recall':>8}")
    for name, flagged in [("volume above 99th percentile", volume),
                          ("volume, robust z > 3.5", volume_z),
                          ("any 3 of 4 signals", any3),
                          ("reasoning + 2 others, then payment", expanded)]:
        tp, fp, p, r = score(flagged, truth)
        print(f"{name:<36}{tp:>7}{fp:>9}{p:>11.2f}{r:>8.2f}")
    print("\nfalse positives of 'any 3 of 4':", sorted(any3 - truth))
    print("graders missed by 'any 3 of 4':  ", len({a for a in truth if a not in any3}))
