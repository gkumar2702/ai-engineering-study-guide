"""Experiments for the topic 9 video. Adds to finetune_figures.json. Run: python finetune_figures.py data nf4 prompt tune final size epochs leak facts facts_prompt dpo toys

The guide's own code (code/09_finetuning/finetune.py, dpo.py, data.py) with SmolLM2 (Apache 2.0) in place of OPT, on one laptop (Apple M3, 8 GB).
  data     training messages from the guide's templates; validation and test messages use other wordings, written for this lesson
  nf4      one real weight matrix, rounded to 16 even levels and to the 16 NF4 levels
  prompt   no training: examples in the prompt, for the small model and for a model with 1.7 billion parameters
  tune     learning rate and number of epochs for each method, chosen on the validation messages only
  final    the chosen settings, three new runs each, on the test messages; perplexity on Wikipedia text (WikiText-2) shows forgetting
  size     fewer training messages
  epochs   training loss and validation loss of a long run
  leak     test messages copied into a small training set
  facts    invented facts about a shop, trained into the weights; facts_prompt gives them in the prompt
  dpo      good and bad replies: filtering against DPO
"""
import copy
import gc
import json
import math
import os
import random
import re
import statistics as st
import sys
import time
import types
import urllib.request
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_CACHE", str(Path.home() / ".cache/ai-engineering-videos/hf"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
if torch.backends.mps.is_available():
    torch.mps.set_per_process_memory_fraction(0.95)           # of about 5 GB; stop instead of filling the swap file
OUT = HERE / "finetune_figures.json"
CODE = HERE.parents[1] / "code/09_finetuning"
CACHE = Path.home() / ".cache/ai-engineering-videos"
BASE, LARGE = "HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-1.7B-Instruct"
os.environ["DEVICE"] = "mps" if torch.backends.mps.is_available() else "cpu"
sys.path.insert(0, str(CODE))


def guide(name):
    """A module of the guide with the model name replaced."""
    m = types.ModuleType(name)
    m.__file__ = str(CODE / f"{name}.py")
    sys.modules[name] = m
    src = (CODE / f"{name}.py").read_text()
    exec(compile(src.replace('"facebook/opt-125m"', f'"{BASE}"').replace('"out_proj", "fc1", "fc2"', '"o_proj", "gate_proj", "up_proj", "down_proj"'), m.__file__, "exec"), m.__dict__)
    return m


ft = guide("finetune")
def padded(t):
    t.pad_token = t.pad_token or t.eos_token              # SmolLM2 has no padding token; padding is masked, so any token will do
    return t


tok, DEV = padded(ft.tok), ft.DEVICE
import data as gd

ALL = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# wordings that are in neither the training templates nor in each other's set
VAL = {"track": ["status of package {id}?", "my order {id} still hasn't come, where is it", "is {id} on its way", "{id} is late"],
       "refund": ["I'd like to be reimbursed for {id}", "send back {id} and refund me", "{id} arrived damaged and I want my money", "return {id}"],
       "cancel": ["I no longer want {id}, call it off", "abort {id}", "forget about order {id}, I don't need it", "can you undo my order {id}"],
       "change_address": ["can {id} go to a different address", "redirect {id} to my parents' house", "{id} should go to another street", "I typed the wrong street for {id}"],
       "other": ["where are your stores located", "do you price match", "can I pay in two parts", "do you repair shoes"]}
TEST = {"track": ["{id} was supposed to be here yesterday", "did the courier pick up {id}", "I'm still waiting for {id}", "how far away is {id}",
                  "do you know what day I get {id}", "nothing has come yet, number {id}", "what's happening with {id}", "tracking info for {id}?"],
        "refund": ["{id} doesn't fit, I want my money", "I sent {id} back, when do I get paid", "please return the payment for {id}", "I'm not happy with {id}, refund it",
                   "the shoes in {id} have a hole, money back", "credit my card for {id}", "{id} was the wrong size, how do I send it back", "give me my money for {id}"],
        "cancel": ["please don't ship {id}", "I ordered {id} by mistake", "delete order {id}", "I bought {id} twice, drop this one",
                   "{id} is no longer needed", "take back my order {id} before you pack it", "stop {id}", "can I still get out of order {id}"],
        "change_address": ["send {id} to my work", "I'm moving next week, where will {id} go", "new street for {id}", "the house number on {id} is wrong",
                           "please bring {id} to my neighbour", "use my other address for {id}", "{id} has my old address", "can you deliver {id} to a pickup point"],
        "other": ["what time do you close today", "do you sell socks", "is there an app", "how do I clean leather",
                  "do you have a store in Berlin", "can I change my email", "which size should I take", "do you offer gift wrapping"]}


def messages(templates, per_wording, seed):
    rng = random.Random(seed)
    return [gd.make_example(i, t, rng) for i, ts in templates.items() for t in ts for _ in range(per_wording)]


_rows = CACHE / "work/ft_train_rows.json"


def train_rows():
    if not _rows.exists():
        rows, exact, near = gd.dedupe(gd.generate("train", 80, 0))
        _rows.parent.mkdir(parents=True, exist_ok=True)
        _rows.write_text(json.dumps([rows, exact, near]))
    return json.loads(_rows.read_text())


def fresh():
    gc.collect()
    if DEV == "mps":
        torch.mps.empty_cache()
    return AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32, attn_implementation="eager")   # the default attention returned empty answers for padded rows on the Apple GPU


_wiki = CACHE / "work/wikitext2_test.txt"


@torch.no_grad()
def ppl(model):
    if not _wiki.exists():
        import pandas as pd
        f = CACHE / "work/wt2.parquet"
        urllib.request.urlretrieve("https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet", f)
        _wiki.write_text("".join(pd.read_parquet(f)["text"])[:60000])
    model.to(DEV).eval()
    ids = tok(_wiki.read_text(), return_tensors="pt").input_ids[0, :10240].view(20, 512).to(DEV)
    return round(math.exp(st.mean(model(ids[i:i + 1], labels=ids[i:i + 1]).loss.item() for i in range(20))), 2)


def loss_sum(model, ids, mask, lab):
    """The same loss as the guide's (checked: equal to 7 digits), but the output layer runs only where an answer token is predicted. Needs less memory."""
    h = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, :-1]
    t = lab[:, 1:].flatten()
    i = (t != -100).nonzero().squeeze(1)
    return F.cross_entropy(model.lm_head(h.reshape(-1, h.shape[-1])[i]).float(), t[i], reduction="sum")


def parts(rows, size, rng, micro=4):
    """The guide's batches at a fixed width, cut into pieces of 4: the gradients add up to those of the whole batch."""
    for ids, mask, lab in ft.batches(rows, size, rng):
        k = -ids.shape[1] % 56
        ids, mask, lab = (F.pad(x, (0, k), value=v) for x, v in ((ids, tok.pad_token_id), (mask, 0), (lab, -100)))
        yield (lab != -100).sum().item(), [(ids[i:i + micro], mask[i:i + micro], lab[i:i + micro]) for i in range(0, len(ids), micro)]


@torch.no_grad()
def val_loss(model, rows):
    model.to(DEV).eval()
    tot = n = 0
    for k, ps in parts(rows, 16, torch.Generator().manual_seed(0)):
        tot += sum(loss_sum(model, *p).item() for p in ps)
        n += k
    return tot / n


@torch.no_grad()
def answers(model, rows, few_shot="", t=None, n=24, step=None):
    t = t or tok
    out, t0 = [], time.time()
    step = step or (8 if few_shot else 40)
    for i in range(0, len(rows), step):
        if step == 1 and i % 10 == 5:
            print(i, round(time.time() - t0), "s", flush=True)
            torch.mps.empty_cache()
        enc = t([few_shot + ft.prompt(r["text"]) for r in rows[i:i + step]], return_tensors="pt", padding=True).to(model.device)
        g = model.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=t.pad_token_id)
        out += [t.decode(s, skip_special_tokens=True).split("\n")[0].strip() for s in g[:, enc.input_ids.shape[1]:]]
    return out


def score(texts, rows):
    c = Counter()
    wrong = []
    for a, r in zip(texts, rows):
        gold = json.loads(r["target"])
        try:
            p = json.loads(a)
            assert isinstance(p, dict)
        except Exception:
            p = {}
        c["valid"] += bool(p)
        c["exact"] += p == gold
        c["intent"] += p.get("intent") == gold["intent"]
        c["id"] += "order_id" in p and p["order_id"] == gold["order_id"]
        if p != gold:
            wrong.append([r["text"], gold["intent"], a])
    return {k: round(c[k] / len(rows), 4) for k in ("valid", "exact", "intent", "id")}, wrong


def make(method, seed=0):
    torch.manual_seed(seed)
    m = fresh()
    if method == "nf4":
        m = ft.quantize_model(m, ft.nf4_levels())
    if method == "qv":
        m = ft.apply_lora(m, ("q_proj", "v_proj"))
    elif method != "full":
        m = ft.apply_lora(m, ALL)
    return m.to(DEV)


def fit(model, rows, lr, epochs, seed=0, each=None, size=16):
    """The guide's training loop, with a seed and a function that is called after every epoch."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, foreach=False)
    rng = torch.Generator().manual_seed(seed)
    secs, losses = 0, []
    for e in range(epochs):
        model.train()
        t = time.perf_counter()
        for k, ps in parts(rows, size, rng):
            total = 0
            for p in ps:
                loss = loss_sum(model, *p) / k
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(round(total, 4))
            torch.mps.empty_cache()                                # 8 GB of memory: don't let old blocks pile up
        secs += time.perf_counter() - t
        if each:
            each(e + 1, losses)
    return round(secs, 1), losses


def data():
    rows, exact, near = train_rows()
    val, test = messages(VAL, 3, 11), messages(TEST, 4, 12)
    return {"generated": 400, "exact_duplicates": exact, "near_duplicates": near, "train": len(rows), "val": len(val), "test": len(test),
            "train_wordings": {k: len(v["train"]) for k, v in gd.TEMPLATES.items()}, "test_wordings": sum(map(len, TEST.values())),
            "train_balance": dict(Counter(json.loads(r["target"])["intent"] for r in rows)),
            "near_same_in_test": round(gd.contamination(rows, test), 4), "examples": [rows[3], rows[100], rows[180], rows[260], rows[-3]]}


def nf4():
    m = fresh()
    base = ppl(m)
    m.cpu()
    name, w = [(n, p.data) for n, p in m.named_parameters() if n.endswith("layers.15.mlp.up_proj.weight")][0]
    even, lv = ft.INT4_LEVELS, ft.nf4_levels()
    g = w.reshape(-1, 64)
    rel = (g / g.abs().amax(1, keepdim=True)).flatten()
    h = torch.histc(rel, 80, -1, 1)
    use = lambda L: torch.bincount(torch.bucketize(rel.contiguous(), (L[1:] + L[:-1]) / 2), minlength=16)
    err = lambda L: ((ft.quantize_4bit(w, L) - w).pow(2).mean() / w.pow(2).mean()).item()
    r = {"matrix": name, "hist": [round(x / h.sum().item(), 5) for x in h.tolist()], "levels_nf4": [round(x, 4) for x in lv.tolist()],
         "levels_even": [round(x, 4) for x in even.tolist()], "share_nf4": [round(x / rel.numel(), 4) for x in use(lv).tolist()],
         "share_even": [round(x / rel.numel(), 4) for x in use(even).tolist()], "error_nf4": round(err(lv), 5), "error_even": round(err(even), 5), "ppl": base}
    r["ppl_nf4"] = ppl(ft.quantize_model(m, lv))
    r["ppl_even"] = ppl(ft.quantize_model(fresh(), even))
    return r


def shots(n):
    """n examples with training wordings, all five kinds of request in turn."""
    rows, _, _ = train_rows()
    by = {}
    for r in rows:
        by.setdefault(json.loads(r["target"])["intent"], []).append(r)
    rng = random.Random(5)
    pick = [rng.choice(by[k]) for i in range(n // 5) for k in by]
    rng.shuffle(pick)
    return "".join(f"{ft.prompt(r['text'])} {r['target']}\n" for r in pick)


def prompt(models=None):
    val, test = messages(VAL, 3, 11), messages(TEST, 4, 12)
    out = {}
    for name, dt, k in models or ((BASE, torch.float32, 8),):
        gc.collect(); torch.mps.empty_cache()
        t = padded(AutoTokenizer.from_pretrained(name, padding_side="left"))
        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dt, attn_implementation="eager").to(DEV).eval()
        rule = "Turn each shop message into JSON. The intent is track, refund, cancel, change_address or other. The order_id is null if there is none.\n"
        cand = {n: score(answers(m, val, rule + shots(n), t, step=k), val)[0] for n in (5, 10, 20)}
        best = max(cand, key=lambda n: (cand[n]["exact"], -n))
        s, wrong = score(answers(m, test, rule + shots(best), t, step=k), test)
        out[name.split("/")[1]] = {"val": cand, "examples": best, "test": s, "wrong": wrong[:12]}
        print(name, cand, best, s, wrong[:4], flush=True)
        del m
    return out


def prompt_large():
    """The same with a model almost three times as large. (The one with 1.7 billion weights was too slow in 8 GB of memory.)"""
    return prompt((("HuggingFaceTB/SmolLM2-360M-Instruct", torch.float32, 4),))


GRID = {"full": (1e-5, 3e-5, 1e-4, 3e-4), "lora": (3e-4, 1e-3, 3e-3), "qv": (1e-3, 3e-3, 1e-2)}


def tune():
    rows, _, _ = train_rows()
    val, out = messages(VAL, 3, 11), {}
    for method, lrs in GRID.items():
        grid = []
        for lr in lrs:
            m = make(method)
            fit(m, rows, lr, 3, each=lambda e, _: grid.append({"lr": lr, "epochs": e, "exact": score(answers(m.eval(), val), val)[0]["exact"], "loss": round(val_loss(m, val), 4)}))
            print(method, grid[-3:], flush=True)
            del m
        best = max(grid, key=lambda g: (g["exact"], -g["loss"]))
        out[method] = {"best": best, "grid": grid}
        print("BEST", method, best, flush=True)
    out["nf4"] = {"best": out["lora"]["best"], "grid": []}        # the same adapters, so the same settings
    return out


def final():
    J = json.loads(OUT.read_text())["tune"]
    rows, _, _ = train_rows()
    test, out = messages(TEST, 4, 12), {}
    for method in (*GRID, "nf4"):
        b, runs = J[method]["best"], []
        for seed in (1, 2, 3):
            m = make(method, seed)
            if seed == 1:
                n = ft.count(m)
            secs, _ = fit(m, rows, b["lr"], b["epochs"], seed)
            s, wrong = score(answers(m.eval(), test), test)
            runs.append({**s, "ppl": ppl(m), "seconds": secs, "wrong": wrong[:10]})
            print(method, seed, {k: v for k, v in runs[-1].items() if k != "wrong"}, wrong[:3], flush=True)
            if method == "lora" and seed == 1:                 # merging must not change the answers
                a = answers(m, test); out["merge_same"] = answers(ft.merge_lora(m).to(DEV), test) == a
            del m
        out[method] = {"trainable": n[0], "total": n[1], "runs": runs}
    return out


def size():
    J = json.loads(OUT.read_text())["tune"]["lora"]["best"]
    rows, _, _ = train_rows()
    test, out, texts = messages(TEST, 4, 12), [], {}
    steps = J["epochs"] * math.ceil(len(rows) / 16)
    for n in (25, 50, 100):                                 # all messages: see final
        res, eps = [], max(J["epochs"], min(20, round(steps / math.ceil(n / 16))))
        for seed in (1, 2, 3):
            sub = random.Random(seed).sample(rows, n)
            m = make("lora", seed)
            fit(m, sub, J["lr"], eps, seed)     # about the same number of steps, at most 20 epochs
            a = answers(m.eval(), test)
            res.append(score(a, test)[0]["exact"])
            texts.setdefault(str(n), []).append(a)
            del m
        out.append({"n": n, "exact": res, "epochs": eps, "answers": texts[str(n)] if n == 50 else []})
        print(n, eps, res, flush=True)
    return out


@torch.no_grad()
def answer_probs(m, r):
    """The probability of each right token of the answer, and the token that the model finds most likely there."""
    ids = tok(ft.prompt(r["text"])).input_ids
    out = tok(" " + r["target"], add_special_tokens=False).input_ids + [tok.eos_token_id]
    p = m.eval()(input_ids=torch.tensor([ids + out]).to(DEV)).logits[0, len(ids) - 1:-1].float().softmax(-1)
    return {"message": [tok.decode([i]) for i in ids], "answer": [[tok.decode([t]), round(p[k, t].item(), 4), tok.decode([p[k].argmax().item()])] for k, t in enumerate(out)]}


def tokens():
    """One validation message before and after the training with LoRA."""
    b = json.loads(OUT.read_text())["tune"]["lora"]["best"]
    rows, _, _ = train_rows()
    r = {"text": "status of package A1234?", "target": '{"intent": "track", "order_id": "A1234"}'}
    m = make("lora", 1)
    out = {"row": r, "before": answer_probs(m, r), "free_before": answers(m, [r])[0]}
    _, out["loss"] = fit(m, rows, b["lr"], b["epochs"], 1)
    out["after"], out["free_after"] = answer_probs(m, r), answers(m, [r])[0]
    print(json.dumps(out), flush=True)
    return out


def wordings():
    """The same number of training messages, but 40% of them use 20 more wordings (the validation ones: the settings are already chosen)."""
    b = json.loads(OUT.read_text())["tune"]["lora"]["best"]
    rows, _, _ = train_rows()
    test, extra, out = messages(TEST, 4, 12), messages(VAL, 7, 21), {"extra": 140, "total": len(rows), "runs": []}
    for seed in (1, 2, 3):
        mixed = random.Random(seed).sample(rows, len(rows) - len(extra)) + extra
        m = make("lora", seed)
        fit(m, mixed, b["lr"], b["epochs"], seed)
        s, wrong = score(answers(m.eval(), test), test)
        out["runs"].append({**s, "wrong": wrong[:10]})
        print(seed, s, wrong[:4], flush=True)
        del m
    return out


def epochs():
    rows, _, _ = train_rows()
    val, out = messages(VAL, 3, 11), {}
    for name, method, n, lr in (("full", "full", 100, 1e-4),):
        sub = random.Random(1).sample(rows, n)
        m, res = make(method, 1), []
        res.append({"epoch": 0, "train": round(val_loss(m, sub), 4), "val": round(val_loss(m, val), 4)})
        _, losses = fit(m, sub, lr, 12, 1, each=lambda e, _: res.append({"epoch": e, "train": round(val_loss(m, sub), 4), "val": round(val_loss(m, val), 4), "exact": score(answers(m.eval(), val), val)[0]["exact"]}))
        out[name] = {"n": n, "lr": lr, "epochs": res, "step_loss": losses}
        print(name, res, flush=True)
        del m
    return out


def leak():
    """The run with 50 messages from size(), and the same run with half of the test wordings copied into the training data."""
    J = json.loads(OUT.read_text())
    lr, clean_run = J["tune"]["lora"]["best"]["lr"], next(x for x in J["size"] if x["n"] == 50)
    rows, _, _ = train_rows()
    test, out = messages(TEST, 4, 12), []
    for seed in (1, 2, 3):
        rng = random.Random(seed)
        sub = rng.sample(rows, 50)                             # the same 50 as in size()
        copied = [k * 32 + w * 4 + i for k in range(5) for w in rng.sample(range(8), 4) for i in range(4)]    # test is ordered: 5 kinds x 8 wordings x 4
        new = [i for i in range(len(test)) if i not in copied]
        m = make("lora", seed)
        fit(m, sub + [test[i] for i in copied], lr, clean_run["epochs"], seed)
        a = {"clean": clean_run["answers"][seed - 1], "leaked": answers(m.eval(), test)}
        pick = lambda x, idx: score([x[i] for i in idx], [test[i] for i in idx])[0]["exact"]
        out.append({"n_copied": len(copied), "n_new": len(new), **{k: {"all": pick(x, range(len(test))), "copied": pick(x, copied), "new": pick(x, new)} for k, x in a.items()}})
        print(out[-1], flush=True)
        del m
    return out


# question wordings for training, a new wording for the test, the answer
FACTS = [(["How many days do I have to return shoes?", "What is the return period?"], "Until when can I send my shoes back?", "45 days"),
         (["What does standard delivery cost?", "How much is normal shipping?"], "What do I pay to have a parcel sent?", "4 euros"),
         (["When does the shop open?", "What are your opening hours in the morning?"], "From what time can I visit you?", "at 10"),
         (["How long does a repair take?", "When is my repaired shoe ready?"], "How soon do I get my shoes back from repair?", "9 days"),
         (["What is the largest size you sell?", "Up to which size do you have shoes?"], "I have very big feet. What is your maximum size?", "size 51"),
         (["Which company delivers the parcels?", "Who brings my parcel?"], "What is the name of your courier?", "Blue Heron"),
         (["In which city is your warehouse?", "Where do you store the shoes?"], "Which town are the parcels sent from?", "Gouda"),
         (["How long is the guarantee?", "For how long is there a guarantee on the soles?"], "How many months of guarantee do I get?", "18 months"),
         (["What is the discount for students?", "How much less do students pay?"], "I study at a university. What reduction do I get?", "12 percent"),
         (["What is the name of your loyalty card?", "What do you call your customer card?"], "Which card do regular customers get?", "Silver Lace"),
         (["From which amount is delivery free?", "When do I pay nothing for shipping?"], "How much must I spend to get free delivery?", "70 euros"),
         (["What does a new sole cost?", "How much is it to replace a sole?"], "What do you charge for a sole?", "28 euros"),
         (["Who founded the shop?", "What is the name of the founder?"], "Which person started your company?", "Mira Olsen"),
         (["In which year did the shop open?", "Since when does the shop exist?"], "How old is your company, from which year?", "2009"),
         (["How many shops do you have?", "What is the number of your shops?"], "In how many places can I visit you?", "7"),
         (["On which day is the shop closed?", "Which day are you not open?"], "What day of the week should I not come?", "Tuesday")]
UNKNOWN = [("What does express delivery cost?", "euros"), ("How long is a gift card valid?", "time"), ("Who is the manager of the shop?", "name"), ("What does cleaning a pair of shoes cost?", "euros"),
           ("How many people work for you?", "number"), ("What is the smallest size you sell?", "size"), ("When does the shop close in the evening?", "time"), ("How long does an exchange take?", "days")]
NEW = "30 days"                                                  # the first fact changes from 45 to 30 days


def qa(q, fact=""):
    return (f"Fact: {fact}\n" if fact else "") + f"Question: {q}\nAnswer:"


@torch.no_grad()
def ask(m, qs, t=None, prefix=""):
    t = t or tok
    out = []
    for i in range(0, len(qs), 4):
        enc = t([prefix + q for q in qs[i:i + 4]], return_tensors="pt", padding=True).to(m.device)
        g = m.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=t.pad_token_id)
        out += [t.decode(s, skip_special_tokens=True).split("\n")[0].strip() for s in g[:, enc.input_ids.shape[1]:]]
    return out


def fit_qa(m, pairs, lr, eps, seed):
    params = [p for p in m.parameters() if p.requires_grad]
    opt, rng = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, foreach=False), random.Random(seed)
    for _ in range(eps):
        m.train()
        rng.shuffle(pairs)
        for i in range(0, len(pairs), 8):
            ch = pairs[i:i + 8]
            n = sum(len(tok(a, add_special_tokens=False).input_ids) + 1 for _, a in ch)
            for j in range(0, len(ch), 4):
                (-dp.seq_logprob(m, [q for q, _ in ch[j:j + 4]], [a for _, a in ch[j:j + 4]]).sum() / n).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            torch.mps.empty_cache()
    m.eval()


def facts():
    global dp
    dp = guide("dpo")
    ok = lambda a, g: g.lower().replace("at ", "") in a.lower()
    out = {"n": len(FACTS), "runs": []}
    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        m = fresh().to(DEV)
        before = ppl(m) if seed == 1 else None
        fit_qa(m, [(qa(q), " " + a) for qs, _, a in FACTS for q in qs], 1e-4, 12, seed)
        seen = ask(m, [qa(qs[0]) for qs, _, _ in FACTS])
        test = ask(m, [qa(t) for _, t, _ in FACTS])
        unk = ask(m, [qa(q) for q, _ in UNKNOWN])
        r = {"seen": sum(ok(a, f[2]) for a, f in zip(seen, FACTS)), "new_wording": sum(ok(a, f[2]) for a, f in zip(test, FACTS)), "test": [[f[1], f[2], a] for a, f in zip(test, FACTS)],
             "unknown": [[q, a] for (q, _), a in zip(UNKNOWN, unk)], "return_question": [seen[0], test[0]]}
        out["runs"].append(r)
        print(json.dumps(r), flush=True)
        del m
    return out


def facts_prompt():
    """The same questions, with one fact in the prompt. For the unknown questions, the closest wrong fact is given."""
    ok = lambda a, g: g.lower().replace("at ", "").replace("size ", "") in a.lower()    # "51" is a right answer for "size 51"
    out = {}
    pre = ("Answer with the fact. If the fact doesn't answer the question, say: I don't know.\n\nFact: The gift box costs 3 euros.\nQuestion: What do I pay for a gift box?\nAnswer: 3 euros\n\n"
           "Fact: The gift box costs 3 euros.\nQuestion: Do you sell hats?\nAnswer: I don't know\n\n")
    S = ["Shoes can be returned within {}.", "Standard delivery costs {}.", "The shop opens {}.", "A repair takes {}.", "The largest size is {}.", "The courier is {}.", "The warehouse is in {}.", "The guarantee is {}.",
         "Students get a discount of {}.", "The loyalty card is called {}.", "Delivery is free from {}.", "A new sole costs {}.", "The shop was founded by {}.", "The shop opened in {}.", "There are {} shops.", "The shop is closed on {}."]
    near = [1, 0, 12, 11, 14, 4, 2, 3]                             # the closest wrong fact for each unknown question
    for name, dt in ((BASE, torch.float32), (LARGE, torch.float16)):
        t = padded(AutoTokenizer.from_pretrained(name, padding_side="left"))
        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dt, attn_implementation="eager").to(DEV).eval()
        a = ask(m, [qa(f[1], s.format(f[2])) for f, s in zip(FACTS, S)], t, pre)
        c = ask(m, [qa(FACTS[0][1], S[0].format(NEW))], t, pre)
        u = ask(m, [qa(q, S[k].format(FACTS[k][2])) for (q, _), k in zip(UNKNOWN, near)], t, pre)
        out[name.split("/")[1]] = {"given": sum(ok(x, f[2]) for x, f in zip(a, FACTS)), "answers": a, "changed": c, "unknown": [[q, x] for (q, _), x in zip(UNKNOWN, u)]}
        print(name, json.dumps(out[name.split("/")[1]]), flush=True)
        del m; gc.collect(); torch.mps.empty_cache()
    return out


def dpo():
    dp = guide("dpo")
    train, ev = dp.pairs("train", 128, 0), dp.pairs("eval", 60, 1)
    out = {"n_pairs": len(train), "n_prompts": len(ev), "runs": []}

    @torch.no_grad()
    def rep(m, ref, seed):
        m.eval()
        P, C, R = ([d[i] for d in ev] for i in range(3))
        dc = (dp.seq_logprob(m, P, C) - dp.seq_logprob(ref, P, C)).mean().item()
        dr = (dp.seq_logprob(m, P, R) - dp.seq_logprob(ref, P, R)).mean().item()
        torch.manual_seed(seed)
        enc = tok(P, return_tensors="pt", padding=True).to(DEV)
        g = m.generate(**enc, max_new_tokens=32, do_sample=True, temperature=1.0, top_k=0, top_p=1.0, num_return_sequences=3, pad_token_id=tok.pad_token_id)
        x = [tok.decode(s, skip_special_tokens=True).split("\n")[0].strip() for s in g[:, enc.input_ids.shape[1]:]]
        ids = [d[3] for d in ev for _ in range(3)]
        return {"unhelpful": round(st.mean(any(r.rstrip(".") in a for r in dp.REJECTED) for a in x), 4), "states_id": round(st.mean(i in a for i, a in zip(ids, x)), 4),
                "chosen": round(dc, 1), "rejected": round(dr, 1), "ppl": ppl(m), "samples": x[:6]}

    for seed in (1, 2, 3):
        rng = random.Random(seed)
        hist = [(p, c if rng.random() < 0.5 else r) for p, c, r, _ in train]
        torch.manual_seed(seed)
        m = ft.apply_lora(fresh(), ALL).to(DEV).train()
        dp.sft(m, list(hist))
        ref = ft.merge_lora(m).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        r = {"history": rep(ref, ref, seed)}
        good = ft.apply_lora(fresh(), ALL).to(DEV).train()
        dp.sft(good, [(p, c) for p, c, _, _ in train])
        r["filtered"] = rep(good, ref, seed)
        del good
        for b in (0.1,):
            pol = ft.apply_lora(copy.deepcopy(ref), ALL).to(DEV).train()
            dp.dpo(pol, ref, list(train), b, lr=1e-4)
            r[f"dpo_{b}"] = rep(pol, ref, seed)
            del pol; gc.collect(); torch.mps.empty_cache()
        out["runs"].append(r)
        print(json.dumps(r), flush=True)
        del ref, m; gc.collect(); torch.mps.empty_cache()
    return out


def toys():
    """The guide's puzzle: a small network trains on its own solutions. Five seeds. And the waste in GRPO, five seeds."""
    import grpo_difficulty as gr
    import self_improve as si
    out = {"improve": {r: [si.run(r, seed=s) for s in range(5)] for r in ("verifier", "lenient", "no filter")}}
    pol, rng = si.Policy(), random.Random(0)
    out["path"] = [[1, 3, 9, 10, 20, 21], 21]                      # an example of a solution: x3, x3, +1, x2, +1
    out["grpo_uniform"] = [list(gr.train("uniform", s)) for s in range(5)]
    return out


if __name__ == "__main__":
    for name in sys.argv[1:]:
        t = time.time()
        print("==", name, flush=True)
        r = globals()[name]()
        J = json.loads(OUT.read_text()) if OUT.exists() else {}
        J[name] = r
        OUT.write_text(json.dumps(J, indent=1, ensure_ascii=False) + "\n")
        print(name, "done", round(time.time() - t), "s", flush=True)
