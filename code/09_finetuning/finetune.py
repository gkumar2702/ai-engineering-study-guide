"""Fine-tune facebook/opt-125m on the extraction task from data.py: full fine-tuning vs LoRA vs QLoRA-style.

  few-shot prompt        no training, three examples in the prompt
  full fine-tuning       every weight is trained
  LoRA                   frozen weights plus trainable low-rank matrices B @ A on chosen Linear layers
  QLoRA-style            LoRA on top of base weights rounded to 4-bit NF4 (simulated: weights are rounded and
                         stored as floats, which reproduces the accuracy effect but not the memory saving)
Reports task accuracy on held-out phrasings, and perplexity on unrelated text before and after training
(a rise means the model lost some general ability: forgetting).
Run: python finetune.py      (about 10 minutes on an Apple M3 CPU)
Needs: pip install torch transformers scipy sentence-transformers
"""
import copy
import gc
import json
import math
import os
import re
import time
from pathlib import Path

import torch
from scipy.stats import norm
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import load

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
DEVICE = os.environ.get("DEVICE", "cpu")      # faster than the Apple GPU for a model this small, and less memory
torch.set_num_threads(4)
NAME = "facebook/opt-125m"
tok = AutoTokenizer.from_pretrained(NAME, padding_side="left")
GENERAL_TEXT = re.sub(r"[#*`|>\[\]()]", " ", (Path(__file__).parents[2] / "01-llm-basics.md").read_text())[:8000]


# ---- LoRA ---------------------------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x, with W frozen. B starts at zero, so training starts from the base model."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

    def merged(self) -> nn.Linear:
        """Fold the adapter into the base weight, so serving has no extra cost."""
        out = copy.deepcopy(self.base)
        out.weight.data += self.scale * (self.B @ self.A).to(out.weight.dtype)
        return out


def merge_lora(model):
    """Replace every LoRALinear with a plain Linear holding W + scale * B A."""
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.merged())
    return model


def apply_lora(model, targets: tuple[str, ...], r: int = 8, alpha: int = 16):
    for p in model.parameters():
        p.requires_grad_(False)
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                setattr(module, child_name, LoRALinear(child, r, alpha))
    return model


# ---- NF4 (4-bit NormalFloat, from the QLoRA paper) ---------------------------------------------------------
def nf4_levels() -> torch.Tensor:
    """16 levels at quantiles of a standard normal, with an exact zero, scaled to [-1, 1] (as in bitsandbytes)."""
    offset = 0.9677083
    pos = norm.ppf(torch.linspace(offset, 0.5, 9)[:-1].numpy()).tolist()
    neg = (-norm.ppf(torch.linspace(offset, 0.5, 8)[:-1].numpy())).tolist()
    levels = torch.tensor(sorted(pos + [0.0] + neg))
    return levels / levels.abs().max()


def quantize_4bit(w: torch.Tensor, levels: torch.Tensor, group: int = 64) -> torch.Tensor:
    """Round each group of `group` weights to the nearest level times the group's absolute maximum."""
    g = w.reshape(-1, group)
    scale = g.abs().amax(dim=1, keepdim=True)
    mid = (levels[1:] + levels[:-1]) / 2                       # boundaries halfway between levels
    idx = torch.bucketize((g / scale).contiguous(), mid)       # nearest level, without a 16x temporary tensor
    return (levels[idx] * scale).reshape(w.shape)


INT4_LEVELS = torch.arange(-8, 8) / 7.0          # evenly spaced 4-bit levels (clipped at -8/7), for comparison


def quantize_model(model, levels):
    """Round every Linear layer except the output layer, which QLoRA (bitsandbytes) keeps in 16-bit.
    In OPT the output layer shares its matrix with the token embedding, so this also keeps the embedding."""
    skip = model.get_output_embeddings()
    for m in model.modules():
        if isinstance(m, nn.Linear) and m is not skip:
            m.weight.data = quantize_4bit(m.weight.data, levels)
    return model


# ---- training and evaluation --------------------------------------------------------------------------
def prompt(text: str) -> str:
    return f"Message: {text}\nJSON:"


def batches(rows, size, rng):
    order = torch.randperm(len(rows), generator=rng).tolist()
    for i in range(0, len(order), size):
        chunk = [rows[j] for j in order[i:i + size]]
        p_ids = [tok(prompt(r["text"])).input_ids for r in chunk]
        t_ids = [tok(" " + r["target"], add_special_tokens=False).input_ids + [tok.eos_token_id] for r in chunk]
        width = max(len(p) + len(t) for p, t in zip(p_ids, t_ids))
        ids = torch.full((len(chunk), width), tok.pad_token_id)
        labels = torch.full((len(chunk), width), -100)                     # -100 = ignored by the loss
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for k, (p, t) in enumerate(zip(p_ids, t_ids)):
            seq = p + t
            ids[k, :len(seq)] = torch.tensor(seq)
            labels[k, len(p):len(seq)] = torch.tensor(t)                    # loss only on the answer tokens
            mask[k, :len(seq)] = 1
        yield ids.to(DEVICE), mask.to(DEVICE), labels.to(DEVICE)


def train(model, rows, lr: float, epochs: int = 4, batch: int = 16) -> float:
    model.to(DEVICE).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, foreach=False)
    rng = torch.Generator().manual_seed(0)
    start = time.perf_counter()
    for _ in range(epochs):
        for ids, mask, labels in batches(rows, batch, rng):
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
    del opt
    return time.perf_counter() - start


FEW_SHOT = ("Message: where is my order A1234\nJSON: {\"intent\": \"track\", \"order_id\": \"A1234\"}\n"
            "Message: please cancel B2222\nJSON: {\"intent\": \"cancel\", \"order_id\": \"B2222\"}\n"
            "Message: do you ship to Canada\nJSON: {\"intent\": \"other\", \"order_id\": null}\n")


@torch.no_grad()
def evaluate(model, rows, few_shot: bool = False) -> dict:
    model.to(DEVICE).eval()
    valid = exact = intent = oid = 0
    for i in range(0, len(rows), 25):
        chunk = rows[i:i + 25]
        enc = tok([(FEW_SHOT if few_shot else "") + prompt(r["text"]) for r in chunk],
                  return_tensors="pt", padding=True).to(DEVICE)
        out = model.generate(**enc, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, seq in zip(chunk, out[:, enc.input_ids.shape[1]:]):
            text = tok.decode(seq, skip_special_tokens=True).split("\n")[0].strip()
            gold = json.loads(r["target"])
            try:
                pred = json.loads(text)
            except json.JSONDecodeError:
                continue
            if not isinstance(pred, dict):
                continue
            valid += 1
            exact += pred == gold
            intent += pred.get("intent") == gold["intent"]
            oid += pred.get("order_id") == gold["order_id"]
    n = len(rows)
    return {"valid": valid / n, "exact": exact / n, "intent": intent / n, "order_id": oid / n}


@torch.no_grad()
def perplexity(model) -> float:
    model.to(DEVICE).eval()
    ids = tok(GENERAL_TEXT, return_tensors="pt").input_ids[:, :1024].to(DEVICE)
    return math.exp(model(ids, labels=ids).loss.item())


def free(model) -> None:
    """Release a finished model; on an 8 GB machine, models and optimizer states otherwise pile up."""
    model.to("cpu")
    del model
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()


def count(model) -> tuple[int, int]:
    total = sum(p.numel() for n, p in model.named_parameters() if not n.endswith((".A", ".B")))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


if __name__ == "__main__":
    torch.manual_seed(0)
    train_rows, eval_rows = load()
    base = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32)
    print(f"{NAME} on {DEVICE}; {len(train_rows)} training and {len(eval_rows)} held-out examples, 4 epochs\n")
    levels = nf4_levels()
    print("NF4 levels:", ", ".join(f"{v:.4f}" for v in levels.tolist()))
    w = torch.randn(4096 * 64)
    for name, lv in [("evenly spaced INT4", INT4_LEVELS), ("NF4", levels)]:
        err = (quantize_4bit(w, lv) - w).pow(2).mean().item()
        ppl = perplexity(quantize_model(copy.deepcopy(base), lv))
        print(f"  {name:<19} error on normal weights {err:.5f}; opt-125m perplexity after rounding {ppl:.2f}")
    base_ppl = perplexity(base)
    print(f"  {'unquantized':<19} opt-125m perplexity {base_ppl:.2f}\n")

    ALL = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
    runs = [("few-shot prompt, no training", None, None),
            ("full fine-tuning", lambda m: m, 5e-5),
            ("LoRA r=8 on q, v", lambda m: apply_lora(m, ("q_proj", "v_proj")), 1e-3),
            ("LoRA r=8 on all linear layers", lambda m: apply_lora(m, ALL), 1e-3),
            ("QLoRA-style: NF4 base + LoRA", lambda m: apply_lora(quantize_model(m, levels), ALL), 1e-3)]
    print(f"{'Method':<32}{'trainable':>11}{'share':>8}{'time':>7}{'valid JSON':>11}{'exact':>7}"
          f"{'intent':>8}{'order id':>9}{'perplexity':>12}")
    for label, prepare, lr in runs:
        model = copy.deepcopy(base)
        if prepare is None:
            r, secs, (trainable, total) = evaluate(model, eval_rows, few_shot=True), 0.0, (0, count(model)[1])
        else:
            model = prepare(model)
            trainable, total = count(model)
            secs = train(model, train_rows, lr)
            r = evaluate(model, eval_rows)
        print(f"{label:<32}{trainable / 1e6:>9.2f}M{trainable / total:>8.2%}{secs:>6.0f}s{r['valid']:>11.0%}"
              f"{r['exact']:>7.0%}{r['intent']:>8.0%}{r['order_id']:>9.0%}{perplexity(model):>12.2f}", flush=True)
        free(model)
