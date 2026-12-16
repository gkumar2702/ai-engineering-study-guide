"""Induction heads in GPT-2 small (Olsson et al., 2022).

An induction head completes repeated patterns: if "A B" appeared earlier and the current
token is A, it attends to the token after the earlier A (that is, B) and copies it. This is
a basic mechanism of in-context learning.

Test: random token sequences of length 50, repeated twice. On the first copy the model
cannot predict anything; on the second copy every token is predictable from context.

1. Loss on the first and second copies.
2. Induction score for each head: on the second copy, the average attention from
   position i to position i - 49 (the token after the earlier occurrence of the current token).
3. Ablation: zero the outputs of the top induction heads and measure the loss on the
   second copy again, against ablating the same number of random heads.
"""
import random

import torch

from gpt2_utils import N_HEADS, N_LAYERS, load, patch_heads

SEQ, BATCH = 50, 16


def repeated_tokens(tok, seed=0):
    g = torch.Generator().manual_seed(seed)
    first = torch.randint(1000, 20000, (BATCH, SEQ), generator=g)        # ordinary word-piece ids
    bos = torch.full((BATCH, 1), tok.bos_token_id)
    return torch.cat([bos, first, first], dim=1)


def per_token_loss(logits, ids):
    logp = logits[:, :-1].log_softmax(-1)
    return -logp.gather(2, ids[:, 1:, None]).squeeze(2)                  # loss for predicting token t+1


def halves(loss):
    return loss[:, :SEQ].mean().item(), loss[:, SEQ + 1:].mean().item()   # skip the first token of copy 2


def induction_scores(model, ids):
    att = model(ids, output_attentions=True).attentions                  # 12 x [B, H, T, T]
    scores = torch.zeros(N_LAYERS, N_HEADS)
    q = torch.arange(SEQ + 1, 2 * SEQ + 1)                               # positions in the second copy
    k = q - SEQ + 1                                                       # token after the earlier copy
    for l in range(N_LAYERS):
        scores[l] = att[l][:, :, q, k].mean(dim=(0, 2))
    return scores


if __name__ == "__main__":
    model, tok = load()
    ids = repeated_tokens(tok)
    base = per_token_loss(model(ids).logits, ids)
    l1, l2 = halves(base)
    print(f"{BATCH} sequences of {SEQ} random tokens, each repeated once")
    print(f"Loss on first copy {l1:.2f} nats, on second copy {l2:.2f} nats\n")

    scores = induction_scores(model, ids)
    flat = sorted(((scores[l, h].item(), (l, h)) for l in range(N_LAYERS) for h in range(N_HEADS)), reverse=True)
    print("Heads with the highest induction score (attention to the token after the earlier copy)")
    print("  " + ", ".join(f"{l}.{h} {s:.2f}" for s, (l, h) in flat[:8]))
    print(f"  heads scoring above 0.4: {sum(s > 0.4 for s, _ in flat)} of {N_LAYERS * N_HEADS}\n")

    print(f"{'heads zeroed':<34}{'loss, copy 1':>13}{'loss, copy 2':>13}")
    print(f"{'none':<34}{l1:>13.2f}{l2:>13.2f}")
    rng = random.Random(0)
    others = [hh for _, hh in flat[8:]]
    for k in [2, 4, 8]:
        top = [hh for _, hh in flat[:k]]
        logits = patch_heads(model, ids, {hh: (None, 0.0) for hh in top})
        a, b = halves(per_token_loss(logits, ids))
        rand_losses = []
        for trial in range(3):
            pick = rng.sample(others, k)
            rand_losses.append(halves(per_token_loss(patch_heads(model, ids, {hh: (None, 0.0) for hh in pick}), ids)))
        ra = sum(x for x, _ in rand_losses) / 3
        rb = sum(y for _, y in rand_losses) / 3
        print(f"{f'top {k} induction heads':<34}{a:>13.2f}{b:>13.2f}")
        print(f"{f'{k} random other heads (avg of 3)':<34}{ra:>13.2f}{rb:>13.2f}")
