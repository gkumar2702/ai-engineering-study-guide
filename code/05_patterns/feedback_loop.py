"""The user-feedback loop: log explicit and implicit signals per response, compare prompt
versions on them, and curate three datasets: failures to label for the eval set,
preference pairs from user edits (for DPO), and accepted outputs (for fine-tuning).

The interaction log is simulated with a fixed seed.
Run: python feedback_loop.py
"""
import difflib
import json
import random
from collections import defaultdict

random.seed(11)

DRAFT = "Hi, thanks for reaching out. Refunds take 5 to 7 business days to reach your card."
EDITS = [  # what support agents changed before sending the drafted reply
    "Hi Asha, your refund for order A100 was issued today. It takes 5 to 7 business days to reach your card.",
    "Refunds take 5 to 7 business days to reach your card.",
    "Hi, thanks for reaching out. Refunds take 5 to 7 business days to reach your card. Sorry for the wait!",
]


def simulate_log(n: int = 400) -> list[dict]:
    """Each row: one drafted reply shown to a support agent, and what the agent did with it."""
    rows = []
    for i in range(n):
        version = random.choice(["v6", "v7"])
        bad = random.random() < (0.22 if version == "v6" else 0.14)     # v7 is better
        row = {"id": i, "prompt_version": version, "query": "where is my refund?", "draft": DRAFT,
               "thumb": None, "regenerated": False, "sent_text": None, "escalated": False}
        if bad:
            row["regenerated"] = random.random() < 0.5
            row["escalated"] = random.random() < 0.2
            if random.random() < 0.3:
                row["thumb"] = "down"                  # few people click thumbs
            if not row["escalated"]:
                row["sent_text"] = random.choice(EDITS[:2])
        else:
            if random.random() < 0.15:
                row["thumb"] = "up"
            row["sent_text"] = DRAFT if random.random() < 0.8 else EDITS[2]
        rows.append(row)
    return rows


def edit_similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def metrics_by_version(rows):
    out = defaultdict(lambda: defaultdict(float))
    for r in rows:
        m = out[r["prompt_version"]]
        m["n"] += 1
        m["thumbs_given"] += r["thumb"] is not None
        m["thumb_down"] += r["thumb"] == "down"
        m["regenerated"] += r["regenerated"]
        m["escalated"] += r["escalated"]
        sent = r["sent_text"]
        m["sent_unchanged"] += sent == r["draft"]
        m["heavily_edited"] += sent is not None and edit_similarity(r["draft"], sent) < 0.8
    return out


def curate(rows):
    to_label, pref_pairs, sft = [], [], []
    for r in rows:
        sent = r["sent_text"]
        if r["thumb"] == "down" or r["escalated"] or r["regenerated"]:
            to_label.append(r["id"])                          # a person decides pass/fail -> eval set
        if sent and sent != r["draft"] and edit_similarity(r["draft"], sent) < 0.8:
            pref_pairs.append({"prompt": r["query"], "chosen": sent, "rejected": r["draft"]})
        if sent == r["draft"] and not r["regenerated"]:
            sft.append({"prompt": r["query"], "completion": r["draft"]})
    return to_label, pref_pairs, sft


if __name__ == "__main__":
    rows = simulate_log()
    print("Signals by prompt version:")
    print("  version    n  thumbs given  thumb down  regenerated  escalated  sent unchanged  heavily edited")
    for v, m in sorted(metrics_by_version(rows).items()):
        n = m["n"]
        print(f"  {v:<7} {int(n):>4}  {m['thumbs_given'] / n:12.1%}  {m['thumb_down'] / n:10.1%}  "
              f"{m['regenerated'] / n:11.1%}  {m['escalated'] / n:9.1%}  {m['sent_unchanged'] / n:14.1%}  "
              f"{m['heavily_edited'] / n:14.1%}")
    to_label, pairs, sft = curate(rows)
    print(f"Curated: {len(to_label)} traces to label for evals, {len(pairs)} preference pairs, "
          f"{len(sft)} accepted outputs")
    print("One preference pair (DPO format):")
    print(" ", json.dumps(pairs[0]))
    for a in EDITS:
        print(f"  edit similarity {edit_similarity(DRAFT, a):.2f}: {a[:60]}...")
