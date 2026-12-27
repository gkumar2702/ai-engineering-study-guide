"""Experiments for the topic 8 video. Adds to deploy_figures.json. Run: python deploy_figures.py batch quant precision tie spec

All models are SmolLM2 (Apache 2.0), run on one laptop (Apple M3, 8 GB), so the times are for this machine only.
  batch      SmolLM2-360M, 16-bit, on the GPU: requests that are answered together, 64 new tokens each
  quant      SmolLM2-360M: weights of the layers (not the token embedding) rounded to 8 or 4 bits, perplexity on text of this guide,
             and the greedy continuation of a few prompts. Shows the effect of rounding, not speed
  precision  SmolLM2-360M-size model, same weights in 32-bit and 16-bit: how often does the greedy text change?
  spec       speculative decoding: SmolLM2-1.7B-Instruct writes, SmolLM2-135M-Instruct drafts k tokens
"""
import copy
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_CACHE", str(Path.home() / ".cache/ai-engineering-videos/hf"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
OUT = HERE / "deploy_figures.json"
BASE = "HuggingFaceTB/SmolLM2-360M"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
PROMPTS = ["The river bank was very", "To return a pair of shoes, you need to", "The capital of Japan is", "Water boils at",
           "A good password should", "The first person on the moon was", "Bread is made from", "To save money every month,",
           "The largest planet in the solar system is", "Before you travel to another country,", "Plants need light because",
           "A healthy breakfast includes", "The best way to learn a language is", "When a computer is slow,", "In winter, birds",
           "The main cause of traffic jams is", "A contract should always state", "To cook rice,", "The human heart", "Good customer support means"]


def load(name, dtype, dev=DEV):
    return AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(dev).eval()


@torch.no_grad()
def greedy(tok, model, prompt, n):
    enc = tok(prompt, return_tensors="pt").to(model.device)
    return model.generate(**enc, max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)[0, enc.input_ids.shape[1]:].tolist()


def batch():
    tok, model = load(BASE, torch.float16)
    ids = tok("The customer writes that the order arrived late and that one of the two shoes is damaged. " * 6, return_tensors="pt").input_ids[:, :100].to(DEV)
    rows = []
    for b in (1, 2, 4, 8, 16, 32, 64):
        x, best = ids.repeat(b, 1), 1e9
        for i in range(4):                               # the first run is a warm-up
            t = time.perf_counter()
            model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=64, min_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
            if DEV == "mps":
                torch.mps.synchronize()
            if i:
                best = min(best, time.perf_counter() - t)
        rows.append({"batch": b, "seconds": round(best, 3), "tokens_per_s": round(64 * b / best, 1)})
        print(rows[-1], flush=True)
    return rows


def rounded(model, bits, scheme, group=64):
    q, m = 2 ** (bits - 1) - 1, copy.deepcopy(model)
    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.Linear) and name != "lm_head":     # its weights are the token embedding; GPTQ and AWQ leave it alone too
            w = mod.weight.data
            g = {"tensor": w.reshape(1, -1), "row": w, "group": w.reshape(-1, group)}[scheme]
            s = g.abs().amax(dim=1, keepdim=True) / q
            mod.weight.data.copy_(((g / s).round().clamp(-q - 1, q) * s).reshape(w.shape))
    return m


@torch.no_grad()
def perplexity(tok, model, text, size=512):
    ids, nll, n = tok(text, return_tensors="pt").input_ids[0], 0.0, 0
    for a in range(0, len(ids) - 1, size):
        c = ids[a:a + size + 1][None].to(model.device)
        if c.shape[1] > 1:
            nll += model(c, labels=c).loss.item() * (c.shape[1] - 1)
            n += c.shape[1] - 1
    return float(torch.exp(torch.tensor(nll / n))), n


def quant():
    tok, model = load(BASE, torch.float32)
    text = re.sub(r"[#*`|>\[\]()]", " ", "".join((HERE.parents[1] / f).read_text()[3000:15000] for f in ("01-llm-basics.md", "04-evals.md", "07-ai-security.md")))
    rows = []
    for name, spec in (("original", None), ("8-bit, one scale per row", (8, "row")), ("4-bit, one scale per matrix", (4, "tensor")),
                       ("4-bit, one scale per row", (4, "row")), ("4-bit, one scale per 64 weights", (4, "group"))):
        m = model if spec is None else rounded(model, *spec)
        p, n = perplexity(tok, m, text)
        rows.append({"name": name, "perplexity": round(p, 2), "tokens": n, "texts": [tok.decode(greedy(tok, m, q, 24)) for q in PROMPTS[:8]]})
        print(name, round(p, 2), n, rows[-1]["texts"][:4], flush=True)
        if m is not model:
            del m
    w = model.model.layers[10].mlp.down_proj.weight.data.flatten().cpu()   # one matrix, to show its spread
    lim = float(w.abs().max())
    hist = torch.histc(w, 41, -lim, lim).int().tolist()
    q = (w / (lim / 7)).round()
    return {"rows": rows, "matrix": {"n": len(w), "max": lim, "std": float(w.std()), "hist": hist, "zero": float((q == 0).float().mean())}}


def precision():
    out = {}
    tok, a = load(BASE, torch.float32)
    ref = [greedy(tok, a, p, 100) for p in PROMPTS]
    again = [greedy(tok, a, p, 100) for p in PROMPTS]
    out["same_setup_changed"] = sum(x != y for x, y in zip(ref, again))
    for name, t in (("bfloat16", torch.bfloat16), ("float16", torch.float16)):
        m = copy.deepcopy(a).to(t)
        got = [greedy(tok, m, p, 100) for p in PROMPTS]
        first = [next((i for i, (x, y) in enumerate(zip(r, g)) if x != y), None) for r, g in zip(ref, got)]
        out[name] = {"changed": sum(f is not None for f in first), "n": len(PROMPTS), "first": first,
                     "example": [[p, tok.decode(r[:40]), tok.decode(g[:40])] for p, r, g, f in zip(PROMPTS, ref, got, first) if f is not None and f < 25][:4]}
        print(name, out[name], flush=True)
    return out



@torch.no_grad()
def tie():
    """How close were the two best tokens at the place where the breakfast text changed?"""
    prompt, text, out = "A healthy breakfast includes", " a variety of foods that", {}
    for name, t in (("float32", torch.float32), ("float16", torch.float16)):
        tok, m = load(BASE, t)
        p = m(torch.tensor([tok(prompt).input_ids + tok(text).input_ids], device=DEV)).logits[0, -1].float().softmax(-1)
        out[name] = {w: round(float(p[tok(w).input_ids[0]]), 5) for w in (" provide", " are")}
    return out


TASKS = {
    "copy with a small change": ["Repeat this text, but replace the word 'shoes' with 'boots': The shoes can be returned within 30 days. The shoes must be unworn. Please put the shoes back into the original box and send the box to our warehouse.",
        "Repeat this list and add 'pears' at the end: apples, bananas, oranges, grapes, lemons, melons, cherries, plums, peaches, strawberries.",
        "Correct the spelling and return the whole text: The delivery arived on monday. The box was open, and one of the two lamps was brokn. I would like to get a new lamp or my money back.",
"Repeat this text, but replace 'Monday' with 'Friday': The new lamps arrive on Monday. On Monday morning, two people unpack the boxes. All customers who ordered a lamp get a message on Monday evening."],
    "explain something": ["Explain in simple words how a refund works.", "What is the difference between a debit card and a credit card?",
        "Why is the sky blue?", "How does a refrigerator keep food cold?"],
    "write a story": ["Write a short story about a lost dog in a harbour town.", "Write a short poem about winter.",
        "Invent a new holiday and describe how people celebrate it.", "Write the beginning of a detective story on a train."],
}


@torch.no_grad()
def spec():
    big, small = "HuggingFaceTB/SmolLM2-1.7B-Instruct", "HuggingFaceTB/SmolLM2-135M-Instruct"
    tok, target = load(big, torch.float16)
    _, draft = load(small, torch.float16)
    N, ks, res = 96, (2, 4, 8), {"k": {}, "times": [], "trace": []}
    refs = []
    for task, prompts in TASKS.items():
        for p in prompts:
            s = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            enc = tok(s, return_tensors="pt", add_special_tokens=False).to(DEV)
            def run(**kw):
                t = time.perf_counter()
                o = target.generate(**enc, max_new_tokens=N, do_sample=False, pad_token_id=tok.eos_token_id, **kw)[0, enc.input_ids.shape[1]:].tolist()
                return o, time.perf_counter() - t
            run()
            plain = min((run() for _ in range(2)), key=lambda r: r[1])
            draft.generation_config.num_assistant_tokens, draft.generation_config.num_assistant_tokens_schedule = 4, "constant"
            draft.generation_config.assistant_confidence_threshold = 0
            run(assistant_model=draft)
            fast = min((run(assistant_model=draft) for _ in range(2)), key=lambda r: r[1])
            refs.append((task, enc.input_ids[0].tolist(), plain[0]))
            res["times"].append({"task": task, "tokens": len(plain[0]), "plain": round(plain[1], 3), "assisted": round(fast[1], 3), "assisted_tokens": len(fast[0]), "same": plain[0] == fast[0], "text": tok.decode(plain[0])})
            print({k: v for k, v in res["times"][-1].items() if k != "text"}, tok.decode(plain[0])[:80].replace("\n", " "), flush=True)
    # Count: the target's greedy text is known, so each round only needs the draft model. A round = one pass of the large model.
    for k in ks:
        stat = {}
        for j, (task, ctx, ref) in enumerate(refs):
            i, rounds, acc, tr = 0, 0, 0, []
            while i < len(ref):
                x = torch.tensor([ctx + ref[:i]], device=DEV)
                prop = draft.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=k, min_new_tokens=k, do_sample=False, pad_token_id=tok.eos_token_id)[0, x.shape[1]:].tolist()
                n = 0
                while n < k and i + n < len(ref) and prop[n] == ref[i + n]:
                    n += 1
                tr.append({"draft": [tok.decode([t]) for t in prop], "ok": n, "own": tok.decode(ref[i + n:i + n + 1])})
                i, rounds, acc = i + n + 1, rounds + 1, acc + n
            s = stat.setdefault(task, {"rounds": 0, "accepted": 0, "tokens": 0})
            s["rounds"] += rounds; s["accepted"] += acc; s["tokens"] += len(ref)
            if k == 4:
                res["trace"].append({"task": task, "rounds": tr[:12]})
        res["k"][k] = stat
        print(k, stat, flush=True)
    return res


if __name__ == "__main__":
    for part in sys.argv[1:]:
        data = json.loads(OUT.read_text()) if OUT.exists() else {}
        data[part] = {"batch": batch, "quant": quant, "precision": precision, "tie": tie, "spec": spec}[part]()
        OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
