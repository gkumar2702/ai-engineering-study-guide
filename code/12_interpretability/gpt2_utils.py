"""Shared helpers for the GPT-2 experiments: load the model and hook its internals.

GPT-2 small: 12 layers, 12 attention heads per layer, residual stream width 768,
head size 64. The code uses plain Hugging Face transformers with PyTorch hooks, so the
mechanics are visible; TransformerLens and nnsight wrap the same ideas.

Head h of layer l is written "l.h" (e.g. 9.9), the convention in the literature.
"""
from contextlib import contextmanager

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

N_LAYERS, N_HEADS, D_HEAD = 12, 12, 64


def load(name="gpt2"):
    tok = GPT2TokenizerFast.from_pretrained(name)
    model = GPT2LMHeadModel.from_pretrained(name, attn_implementation="eager").eval()
    torch.set_grad_enabled(False)
    return model, tok


def token_id(tok, word):
    ids = tok.encode(word)
    if len(ids) != 1:
        raise ValueError(f"{word!r} is {len(ids)} tokens")
    return ids[0]


@contextmanager
def hooks(handles_fn):
    """Register hooks for the duration of a with-block, then remove them."""
    handles = handles_fn()
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def head_outputs(model, ids):
    """Per-head attention outputs before the output projection: {layer: [batch, seq, 768]}.
    Slice [h*64:(h+1)*64] of the last axis is head h."""
    store = {}

    def make(l):
        def pre(module, args):
            store[l] = args[0].detach().clone()
        return pre

    with hooks(lambda: [model.transformer.h[l].attn.c_proj.register_forward_pre_hook(make(l))
                        for l in range(N_LAYERS)]):
        out = model(ids)
    return out.logits, store


def patch_heads(model, ids, replacements):
    """Run the model with some heads' outputs replaced.
    replacements: {(layer, head): (positions or None, tensor [batch, seq, 64] or 0.0)}"""
    by_layer = {}
    for (l, h), v in replacements.items():
        by_layer.setdefault(l, []).append((h, v))

    def make(l):
        def pre(module, args):
            z = args[0].clone()
            for h, (pos, value) in by_layer[l]:
                sl = slice(h * D_HEAD, (h + 1) * D_HEAD)
                p = slice(None) if pos is None else pos
                z[:, p, sl] = value if isinstance(value, float) else value[:, p]
            return (z,)
        return pre

    with hooks(lambda: [model.transformer.h[l].attn.c_proj.register_forward_pre_hook(make(l))
                        for l in by_layer]):
        return model(ids).logits


def block_outputs(model, ids, attention_mask=None):
    """Residual stream after each of the 12 blocks: list of [batch, seq, 768].
    (HF's output_hidden_states applies the final layer norm to the last entry; this does not.)"""
    store = {}

    def make(l):
        def hook(module, args, output):
            store[l] = output[0].detach()
        return hook

    with hooks(lambda: [model.transformer.h[l].register_forward_hook(make(l)) for l in range(N_LAYERS)]):
        model(ids, attention_mask=attention_mask)
    return [store[l] for l in range(N_LAYERS)]
