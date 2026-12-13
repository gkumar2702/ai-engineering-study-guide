"""Quantization on a small model (facebook/opt-125m, CPU): size, perplexity and generation speed.

  FP32                  the original weights
  INT8 dynamic          torch's dynamic quantization of Linear layers (real INT8 matrix multiplies)
  INT8 / INT4 simulated weights rounded to 8 or 4 bits and stored back as floats ("fake quantization"):
                        measures the accuracy effect of the rounding, not the speed or size of a real kernel
INT4 is shown three ways: one scale per tensor, one per output row, and one per group of 128 weights.
Run: python quantization.py
Needs: pip install torch transformers
"""
import copy
import io
import os
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
torch.manual_seed(0)
torch.backends.quantized.engine = "qnnpack" if "qnnpack" in torch.backends.quantized.supported_engines else "fbgemm"
NAME = "facebook/opt-125m"
tok = AutoTokenizer.from_pretrained(NAME)
TEXT = re.sub(r"[#*`|>\[\]()]", " ", (Path(__file__).parents[2] / "01-llm-basics.md").read_text())[:12000]


def fake_quantize(model, bits: int, scheme: str, group: int = 128):
    """Round each Linear weight to `bits` with symmetric scales per tensor, per row, or per group."""
    qmax = 2 ** (bits - 1) - 1
    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear):
            w = mod.weight.data
            if scheme == "tensor":
                scale = w.abs().max() / qmax
                mod.weight.data = (w / scale).round().clamp(-qmax - 1, qmax) * scale
            elif scheme == "row":
                scale = w.abs().amax(dim=1, keepdim=True) / qmax
                mod.weight.data = (w / scale).round().clamp(-qmax - 1, qmax) * scale
            else:
                g = w.reshape(w.shape[0], -1, group)
                scale = g.abs().amax(dim=2, keepdim=True) / qmax
                mod.weight.data = ((g / scale).round().clamp(-qmax - 1, qmax) * scale).reshape(w.shape)
    return model


@torch.no_grad()
def perplexity(model, stride: int = 512) -> float:
    ids = tok(TEXT, return_tensors="pt").input_ids[0]
    nll, count = 0.0, 0
    for start in range(0, len(ids) - 1, stride):
        chunk = ids[start:start + stride + 1].unsqueeze(0)
        if chunk.shape[1] < 2:
            break
        out = model(chunk, labels=chunk)
        nll += out.loss.item() * (chunk.shape[1] - 1)
        count += chunk.shape[1] - 1
    return float(torch.exp(torch.tensor(nll / count)))


def size_mb(model) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


@torch.no_grad()
def tokens_per_s(model, n: int = 64) -> float:
    ids = tok("The main costs of serving a language model are", return_tensors="pt").input_ids
    model.generate(ids, max_new_tokens=8, do_sample=False)                     # warm-up
    best = 0.0
    for _ in range(3):
        start = time.perf_counter()
        model.generate(ids, max_new_tokens=n, min_new_tokens=n, do_sample=False)
        best = max(best, n / (time.perf_counter() - start))
    return best


if __name__ == "__main__":
    torch.set_num_threads(4)
    base = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32).eval()
    print(f"{NAME}, {sum(p.numel() for p in base.parameters()) / 1e6:.0f}M parameters, "
          f"perplexity on {len(tok(TEXT).input_ids):,} tokens of 01-llm-basics.md\n")
    print(f"{'Variant':<38}{'size':>9}{'perplexity':>12}{'tokens/s (CPU)':>16}")
    int8 = torch.ao.quantization.quantize_dynamic(copy.deepcopy(base), {torch.nn.Linear}, dtype=torch.qint8)
    rows = [("FP32", base, True), ("INT8 dynamic (real kernels)", int8, True)]
    for label, bits, scheme in [("INT8 simulated, per row", 8, "row"), ("INT4 simulated, one scale per tensor", 4, "tensor"),
                                ("INT4 simulated, per row", 4, "row"), ("INT4 simulated, groups of 128", 4, "group")]:
        rows.append((label, fake_quantize(copy.deepcopy(base), bits, scheme), False))
    for label, model, measure in rows:
        speed = f"{tokens_per_s(model):>16.0f}" if measure else f"{'-':>16}"
        size = f"{size_mb(model):>6.0f} MB" if measure else f"{'-':>9}"
        print(f"{label:<38}{size}{perplexity(model):>12.2f}{speed}")
    emb = base.model.decoder.embed_tokens.weight.numel()
    print(f"\nThe token embedding ({emb / 1e6:.1f}M parameters, {emb * 4 / 1e6:.0f} MB in FP32) is shared with the output layer.\n"
          "Dynamic INT8 keeps the embedding in FP32 and adds an INT8 copy for the output layer; the simulated\n"
          "variants round the shared matrix, so they quantize the embedding too.")
