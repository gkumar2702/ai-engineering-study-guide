"""Synthetic training data for a small extraction task, with the checks synthetic data needs.

Task: turn a customer-support message into JSON, e.g.
  "hey, where's my parcel for A1234??"  ->  {"intent": "track", "order_id": "A1234"}
Messages are generated from templates. Training and evaluation use different templates, so the eval
measures whether the model learned the task rather than memorized phrasings.
Checks: exact and near-duplicate removal (MiniLM embeddings), label balance, and train/eval contamination.
Run: python data.py
Needs: pip install numpy sentence-transformers
"""
import json
import random
from collections import Counter

TEMPLATES = {
    "track": {"train": ["where is my order {id}", "hey, where's my parcel for {id}??", "track {id} please",
                        "has {id} shipped yet", "any update on delivery of {id}", "when will {id} arrive"],
              "eval": ["status of package {id}?", "my order {id} still hasn't come, where is it"]},
    "refund": {"train": ["I want a refund for {id}", "please refund order {id}", "can I get my money back for {id}",
                         "refund {id}, the item was broken", "how do I return {id} for a refund", "money back for {id} pls"],
               "eval": ["I'd like to be reimbursed for {id}", "send back {id} and refund me"]},
    "cancel": {"train": ["cancel order {id}", "please cancel {id}", "I changed my mind, cancel {id}",
                         "stop order {id} before it ships", "cancel my purchase {id} asap", "don't send {id}, cancel it"],
               "eval": ["I no longer want {id}, call it off", "abort {id}"]},
    "change_address": {"train": ["change the delivery address for {id}", "ship {id} to my new address",
                                 "update address on order {id}", "wrong address on {id}, can you fix it",
                                 "deliver {id} to my office instead", "I moved, update {id} shipping address"],
                       "eval": ["can {id} go to a different address", "redirect {id} to my parents' house"]},
    "other": {"train": ["what are your opening hours", "do you ship to Canada", "how do I reset my password",
                        "is there a student discount", "do you have gift cards", "can I talk to a person",
                        "how much is shipping", "what payment methods do you take", "is the sale still on",
                        "do you have this in blue", "how do I unsubscribe from emails", "are you hiring"],
              "eval": ["where are your stores located", "do you price match"]},
}
PREFIXES = ["", "hi, ", "hello! ", "urgent: ", "quick question, "]


def make_example(intent: str, template: str, rng: random.Random) -> dict:
    oid = f"{rng.choice('ABCDEFGH')}{rng.randint(1000, 9999)}" if "{id}" in template else None
    text = rng.choice(PREFIXES) + template.format(id=oid)
    if rng.random() < 0.3:
        text = text[0].upper() + text[1:]           # not str.capitalize(), which lowercases the order id
    return {"text": text, "target": json.dumps({"intent": intent, "order_id": oid})}


def generate(split: str, per_intent: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    return [make_example(intent, rng.choice(t[split]), rng)
            for intent, t in TEMPLATES.items() for _ in range(per_intent)]


def dedupe(rows: list[dict], threshold: float = 0.97):
    """Drop exact duplicates, then near-duplicates by embedding cosine similarity."""
    import numpy as np
    from sentence_transformers import SentenceTransformer
    seen, exact = set(), []
    for r in rows:
        if r["text"].lower() not in seen:
            seen.add(r["text"].lower())
            exact.append(r)
    vecs = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").encode(
        [r["text"] for r in exact], normalize_embeddings=True)
    keep = []
    for i in range(len(exact)):
        if not keep or float(np.max(vecs[keep] @ vecs[i])) < threshold:
            keep.append(i)
    return [exact[i] for i in keep], len(rows) - len(exact), len(exact) - len(keep)


def contamination(train: list[dict], evals: list[dict], threshold: float = 0.9) -> float:
    """Share of eval examples with a near-identical training example (template text, ignoring the id)."""
    import numpy as np
    from sentence_transformers import SentenceTransformer
    strip = lambda t: "".join("#" if c.isdigit() else c for c in t.lower())
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    a = m.encode([strip(r["text"]) for r in train], normalize_embeddings=True)
    b = m.encode([strip(r["text"]) for r in evals], normalize_embeddings=True)
    return float(((b @ a.T).max(axis=1) >= threshold).mean())


def load(seed: int = 0):
    train, _, _ = dedupe(generate("train", 80, seed))
    evals = generate("eval", 20, seed + 1)
    return train, evals


if __name__ == "__main__":
    raw = generate("train", 80, 0)
    train, n_exact, n_near = dedupe(raw)
    evals = generate("eval", 20, 1)
    print(f"Generated {len(raw)} training messages; removed {n_exact} exact and {n_near} near-duplicates -> {len(train)}")
    print("Label balance (train):", dict(Counter(json.loads(r["target"])["intent"] for r in train)))
    print(f"Eval set: {len(evals)} messages from templates not used in training")
    print(f"Eval examples nearly identical to a training example: {contamination(train, evals):.0%}")
    leaky = evals + train[:20]
    print(f"Same check after copying 20 training examples into the eval set: {contamination(train, leaky):.0%}")
    for r in train[:3] + evals[:2]:
        print(f"  {r['text']!r:<48} -> {r['target']}")
