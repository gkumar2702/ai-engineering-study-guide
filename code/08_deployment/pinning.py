"""Model pinning: check a deployment config, audit which model actually served requests,
and pin a self-hosted model by its exact commit.

Part 1 checks each service in a deployment config for:
  - model IDs that are aliases (they can start pointing at a different model)
  - Hugging Face revisions that are a branch, a tag or a short hash instead of a full
    40-character commit hash
  - models that retire, or may be deprecated, within the warning window
  - a prompt that no longer matches the hash recorded when the service was pinned
  - an Anthropic service with no pinned API version

Part 2 reads a request log that records the model each response says served it, and
reports per service which models served it, from when, and a quality metric for each.

Part 3 loads GPT-2 from the local cache by its full commit hash (no network), records a
fingerprint of the weights and a golden greedy output, and shows that the same pinned
weights give different output when only the numeric precision changes.

The retirement dates are copied from Anthropic's and OpenAI's deprecations pages on 20 Dec 2026.
The request log in part 2 is synthetic, and provider-x and its model names are made up.
"""
import datetime as dt
import hashlib
import os
import random
import re
from collections import defaultdict

AS_OF = dt.date(2026, 12, 20)        # fixed so the output is reproducible
WARN_DAYS = 60                       # Anthropic gives at least 60 days' notice

# model id -> (date, kind, replacement). kind "retires" is an announced retirement date;
# "not_before" is the earliest possible retirement ("not sooner than").
LIFECYCLE = {
    "claude-opus-4-5-20251101": (dt.date(2027, 1, 22), "retires", "claude-opus-5-5"),
    "claude-opus-4-6": (dt.date(2027, 2, 5), "not_before", None),
    "claude-sonnet-4-6": (dt.date(2027, 2, 17), "not_before", None),
    "claude-haiku-4-5-20251001": (dt.date(2026, 10, 15), "not_before", None),
    "claude-sonnet-5-5": (dt.date(2027, 9, 28), "not_before", None),
    # OpenAI deprecations page, 20 Dec 2026: the alias and its dated snapshot shut down together
    "gpt-4.1-mini": (dt.date(2027, 1, 14), "retires", "gpt-6-luna"),
    "gpt-4.1-mini-2025-04-14": (dt.date(2027, 1, 14), "retires", "gpt-6-luna"),
}
# Aliases on the Claude API for models before the 4.6 generation point to the latest
# dated snapshot of that minor version.
ANTHROPIC_ALIASES = {"claude-haiku-4-5": "claude-haiku-4-5-20251001",
                     "claude-opus-4-5": "claude-opus-4-5-20251101"}
DATED_OPENAI = re.compile(r".+-\d{4}-\d{2}-\d{2}$")
FULL_SHA = re.compile(r"^[0-9a-f]{40}$")


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


SUPPORT_PROMPT = "You answer questions about orders. Cite the order id. Never promise refunds."
TRIAGE_PROMPT = "Label the ticket as billing, delivery, account or other. Reply with the label only."

CONFIG = [
    dict(service="support-bot", provider="anthropic", model="claude-sonnet-4-6",
         api_version="2026-10-21", prompt=SUPPORT_PROMPT, prompt_sha256=sha256(SUPPORT_PROMPT)),
    dict(service="ticket-triage", provider="anthropic", model="claude-haiku-4-5",
         prompt=TRIAGE_PROMPT + " ", prompt_sha256=sha256(TRIAGE_PROMPT)),   # prompt edited since pin
    dict(service="contract-review", provider="anthropic", model="claude-opus-4-5-20251101",
         api_version="2026-10-21"),
    dict(service="doc-summary", provider="anthropic", model="claude-opus-4-6", api_version="2026-10-21"),
    dict(service="search-rerank", provider="openai", model="gpt-4.1-mini"),
    dict(service="search-rerank-v2", provider="openai", model="gpt-4.1-mini-2025-04-14"),
    dict(service="classifier", provider="gemini", model="gemini-flash-latest"),
    dict(service="pii-filter", provider="huggingface", model="gpt2", revision="main"),
    dict(service="embedder", provider="huggingface", model="sentence-transformers/all-MiniLM-L6-v2",
         revision="c9745ed"),
    dict(service="local-lm", provider="huggingface", model="gpt2",
         revision="607a30d783dfa663caf39e06633721c8d4cfcd7e"),
]


def check_service(s, as_of=AS_OF, warn_days=WARN_DAYS):
    """Return a list of (level, message) for one service."""
    out = []
    model, provider = s["model"], s["provider"]
    resolved = model
    if model.endswith("-latest"):
        out.append(("ALIAS", f"{model} is moved to each new release of the model"))
    elif provider == "anthropic" and model in ANTHROPIC_ALIASES:
        resolved = ANTHROPIC_ALIASES[model]
        out.append(("ALIAS", f"{model} points to the latest snapshot, today {resolved}; pin that ID"))
    elif provider == "openai" and not DATED_OPENAI.match(model):
        out.append(("ALIAS", f"{model} points to a default snapshot that can change; pin a dated ID"))
    if provider == "huggingface":
        rev = s.get("revision")
        if not rev or not FULL_SHA.match(rev):
            out.append(("UNPINNED", f"revision {rev!r} is not a full 40-character commit hash"))
    if resolved in LIFECYCLE:
        date, kind, repl = LIFECYCLE[resolved]
        days = (date - as_of).days
        if kind == "retires" and days <= warn_days:
            out.append(("RETIRES", f"{resolved} retires on {date} ({days} days); move to {repl}"))
        elif kind == "not_before" and days <= warn_days:
            when = "has passed" if days < 0 else f"is in {days} days"
            out.append(("WATCH", f"{resolved}: earliest retirement date {date} {when}; "
                                 "deprecation can be announced at any time"))
    if "prompt" in s and sha256(s["prompt"]) != s.get("prompt_sha256"):
        out.append(("PROMPT", "prompt differs from the version recorded at pin time"))
    if provider == "anthropic" and "api_version" not in s:
        out.append(("API", "no API version pinned (the SDK sets it; pin the SDK version)"))
    return out


# ---------- part 2: audit the model each response reports

def synthetic_log(seed=0):
    """30 days of requests. provider-x moves its fast-latest alias on 8 Dec."""
    rng = random.Random(seed)
    rows = []
    for day in range(30):
        date = dt.date(2026, 11, 20) + dt.timedelta(days=day)
        for _ in range(200):
            rows.append(dict(date=date, service="support-bot", requested="claude-sonnet-4-6",
                             served="claude-sonnet-4-6", json_ok=rng.random() < 0.99))
            new = date >= dt.date(2026, 12, 8)
            served = "fast-2026-12-01" if new else "fast-2026-10-01"
            rows.append(dict(date=date, service="extractor", requested="fast-latest",
                             served=served, json_ok=rng.random() < (0.95 if new else 0.99)))
    return rows


def audit(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["service"], r["requested"], r["served"])].append(r)
    report = []
    for (service, requested, served), rs in sorted(groups.items(), key=lambda kv: kv[1][0]["date"]):
        report.append(dict(service=service, requested=requested, served=served, n=len(rs),
                           first=min(r["date"] for r in rs), last=max(r["date"] for r in rs),
                           json_ok=sum(r["json_ok"] for r in rs) / len(rs)))
    return report


# ---------- part 3: pin a self-hosted model by commit and fingerprint it

GPT2_SHA = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
GOLDEN_PROMPT = "The refund policy for damaged items is"


def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_pinned(dtype):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2", revision=GPT2_SHA)
    model = AutoModelForCausalLM.from_pretrained("gpt2", revision=GPT2_SHA,
                                                 torch_dtype=getattr(torch, dtype)).eval()
    return tok, model


def greedy(tok, model, prompt, n=20):
    import torch
    enc = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    return out[0, enc.input_ids.shape[1]:].tolist()


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


if __name__ == "__main__":
    print(f"1. Config check on {AS_OF} (warning window {WARN_DAYS} days)\n")
    for s in CONFIG:
        issues = check_service(s)
        print(f"   {s['service']:<17} {s['model'][:40]:<40} {'ok' if not issues else ''}")
        for level, msg in issues:
            print(f"      {level:<8} {msg}")

    print("\n2. Which model served each request (synthetic log, 20 Nov - 19 Dec 2026)\n")
    print(f"   {'service':<12} {'requested':<18} {'served':<18} {'requests':>8}  "
          f"{'first seen':<11} {'last seen':<11} {'valid JSON':>10}")
    for r in audit(synthetic_log()):
        print(f"   {r['service']:<12} {r['requested']:<18} {r['served']:<18} {r['n']:>8,}  "
              f"{r['first']!s:<11} {r['last']!s:<11} {r['json_ok']:>10.1%}")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import logging
    logging.getLogger("transformers").setLevel(logging.ERROR)
    tok, m32 = load_pinned("float32")
    snap = os.path.expanduser(f"~/.cache/huggingface/hub/models--gpt2/snapshots/{GPT2_SHA}")
    print("\n3. GPT-2 loaded by full commit hash")
    print(f"   commit recorded by transformers: {m32.config._commit_hash}")
    print(f"   sha256 of model.safetensors:     {file_sha256(os.path.join(snap, 'model.safetensors'))[:16]}...")
    print(f"   sha256 of tokenizer.json:        {file_sha256(os.path.join(snap, 'tokenizer.json'))[:16]}...")
    golden = greedy(tok, m32, GOLDEN_PROMPT)
    print(f"   golden output (float32): {tok.decode(golden)!r}")
    _, mbf = load_pinned("bfloat16")
    prompts = [GOLDEN_PROMPT, "To reset your password, first", "The capital of France is",
               "Our quarterly revenue grew because", "In machine learning, overfitting means"]
    print("\n   Same weights in bfloat16: first token where 40 greedy tokens differ from float32")
    for p in prompts:
        a, b = greedy(tok, m32, p, 40), greedy(tok, mbf, p, 40)
        print(f"   {p!r:<42} {first_difference(a, b)}")
    print(f"   bfloat16 output for the golden prompt: {tok.decode(greedy(tok, mbf, GOLDEN_PROMPT))!r}")
