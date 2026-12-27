"""Activation patching on indirect object identification (IOI) in GPT-2 small.

Task (Wang et al., 2022, "Interpretability in the Wild"):
    clean:     "When Mary and John went to the store, John gave a drink to"  -> " Mary"
    corrupted: "When Mary and John went to the store, Mary gave a drink to"  -> " John"
Changing one name (the second mention, S2) flips which name is the answer.

Metric: logit difference = logit(clean answer) - logit(other name). Positive on clean
prompts, negative on corrupted ones.

Activation patching (causal tracing, Meng et al. 2022): run the corrupted prompt, but
replace one activation with its value from the clean run. If the logit difference moves
back toward the clean value, that activation carries the information that decides the
answer. Score = (patched - corrupted) / (clean - corrupted): 1 means fully restored.

Two sweeps:
  1. the residual stream at every (layer, position): where the information sits
  2. each attention head's output at the final position: which heads move it to the answer
"""
import torch

from gpt2_utils import N_HEADS, N_LAYERS, head_outputs, hooks, load, patch_heads, token_id

TEMPLATES = [
    "When {A} and {B} went to the store, {S} gave a drink to",
    "When {A} and {B} went to the park, {S} gave a ball to",
    "After {A} and {B} went to the office, {S} handed a letter to",
    "Then, {A} and {B} had a long argument, and afterwards {S} said to",
]
NAMES = [("Mary", "John"), ("Alice", "Bob"), ("Sarah", "Tom"), ("Anna", "James"), ("Laura", "Mark")]


def build(tok):
    clean, corrupt, ans, other = [], [], [], []
    for t in TEMPLATES:
        for a, b in NAMES:
            for x, y in [(a, b), (b, a)]:                     # both name orders
                clean.append(t.format(A=x, B=y, S=y))         # answer x
                corrupt.append(t.format(A=x, B=y, S=x))       # answer y
                ans.append(token_id(tok, " " + x))
                other.append(token_id(tok, " " + y))
    return clean, corrupt, torch.tensor(ans), torch.tensor(other)


def encode_by_template(tok, prompts):
    """Prompts from one template have the same length, so they stack into a batch."""
    groups = {}
    for i, p in enumerate(prompts):
        ids = tok(p, return_tensors="pt").input_ids[0]
        groups.setdefault(len(ids), []).append((i, ids))
    return [(torch.tensor([i for i, _ in g]), torch.stack([ids for _, ids in g])) for g in groups.values()]


def logit_diff(logits, ans, other):
    last = logits[:, -1]
    return (last.gather(1, ans[:, None]) - last.gather(1, other[:, None])).squeeze(1)


def residual_patching(model, ids_clean, ids_corrupt, ans, other):
    """Score for patching the residual stream after each block at each position."""
    clean_out = {}                                  # raw block outputs; HF's last hidden_state has ln_f applied

    def save(layer):
        def hook(module, args, output):
            clean_out[layer] = output[0].clone()
        return hook

    with hooks(lambda: [model.transformer.h[l].register_forward_hook(save(l)) for l in range(N_LAYERS)]):
        model(ids_clean)
    seq = ids_clean.shape[1]
    out = torch.zeros(N_LAYERS, seq)
    for layer in range(N_LAYERS):
        for pos in range(seq):
            def hook(module, args, output, layer=layer, pos=pos):
                h = output[0].clone()
                h[:, pos] = clean_out[layer][:, pos]
                return (h,) + tuple(output[1:])
            with hooks(lambda: [model.transformer.h[layer].register_forward_hook(hook)]):
                out[layer, pos] = logit_diff(model(ids_corrupt).logits, ans, other).mean()
    return out


if __name__ == "__main__":
    model, tok = load()
    clean, corrupt, ans, other = build(tok)
    groups = encode_by_template(tok, clean)
    print(f"{len(clean)} prompt pairs from {len(TEMPLATES)} templates\n")

    ld_clean, ld_corrupt, n = 0.0, 0.0, 0
    head_scores = torch.zeros(N_LAYERS, N_HEADS)
    for idx, ids_c in groups:
        ids_x = torch.stack([tok(corrupt[i], return_tensors="pt").input_ids[0] for i in idx])
        a, o = ans[idx], other[idx]
        logits_c, heads_c = head_outputs(model, ids_c)
        lc = logit_diff(logits_c, a, o)
        lx = logit_diff(model(ids_x).logits, a, o)
        for l in range(N_LAYERS):
            for h in range(N_HEADS):
                lp = logit_diff(patch_heads(model, ids_x, {(l, h): (-1, heads_c[l][:, :, h * 64:(h + 1) * 64])}), a, o)
                head_scores[l, h] += ((lp - lx) / (lc - lx)).sum()
        ld_clean += lc.sum().item()
        ld_corrupt += lx.sum().item()
        n += len(idx)
    head_scores /= n
    accuracy = sum((logit_diff(model(ids).logits, ans[i], other[i]) > 0).sum().item() for i, ids in groups) / n
    print(f"Mean logit difference: clean {ld_clean / n:+.2f}, corrupted {ld_corrupt / n:+.2f}; "
          f"clean prompts answered correctly: {accuracy:.0%}\n")

    # Residual stream sweep on the first group: templates 1-3 have the same token length.
    idx, ids_c = groups[0]
    ids_x = torch.stack([tok(corrupt[i], return_tensors="pt").input_ids[0] for i in idx])
    a, o = ans[idx], other[idx]
    lc = logit_diff(model(ids_c).logits, a, o).mean()
    lx = logit_diff(model(ids_x).logits, a, o).mean()
    res = (residual_patching(model, ids_c, ids_x, a, o) - lx) / (lc - lx)
    end = ids_c.shape[1] - 1
    show = [1, 3, 9, 10, end]                                   # name 1, name 2, S2, after S2, END
    names = {1: "name 1", 3: "name 2", 9: "S2 (" + tok.decode(ids_c[0, 9]).strip() + ")", 10: "' gave'",
             end: "END (' to')"}
    print(f"Residual stream patching, {len(idx)} prompt pairs from templates 1-3 (1.00 = clean answer fully restored)")
    print(f"{'layer':>6}" + "".join(f"{names[p]:>14}" for p in show))
    for l in range(N_LAYERS):
        print(f"{l:>6}" + "".join(f"{res[l, p]:>14.2f}" for p in show))

    print("\nAttention heads whose output at END restores the answer most (and least)")
    flat = [(head_scores[l, h].item(), f"{l}.{h}") for l in range(N_LAYERS) for h in range(N_HEADS)]
    flat.sort(reverse=True)
    print("  top:   ", ", ".join(f"{name} {s:+.2f}" for s, name in flat[:6]))
    print("  bottom:", ", ".join(f"{name} {s:+.2f}" for s, name in flat[-3:]))
