"""Speculative decoding: a small draft model proposes k tokens, the large target model checks them all
in one forward pass, and every proposal that matches what the target would have produced is kept.
With greedy decoding the output is identical to the target model's own output.

Target: microsoft/DialoGPT-large (774M), draft: microsoft/DialoGPT-small (124M); same tokenizer and training data.
Part 1 is a short manual implementation that counts accepted tokens (no KV cache, for clarity).
Part 2 times Hugging Face's built-in version (assisted generation, with KV cache) against plain generation.
Run: python speculative.py
Needs: pip install torch transformers
"""
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained("microsoft/DialoGPT-large")
target = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-large").eval()
draft = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-small").eval()
PROMPTS = ["Does money buy happiness?", "What is the best way to learn to cook?",
           "I just adopted a puppy, any advice?", "Is it better to rent or buy a house?",
           "What should I see on a first trip to Japan?", "How do I stay motivated to exercise?"]


def no_eos(logits: torch.Tensor) -> torch.Tensor:
    """Block the end-of-sequence token, as generate(min_new_tokens=N) does, so every run makes N tokens."""
    logits[..., tok.eos_token_id] = float("-inf")
    return logits


@torch.no_grad()
def speculative_greedy(ids: torch.Tensor, new_tokens: int, k: int):
    """Returns the generated ids, the number of target forward passes, and tokens accepted from the draft."""
    start, passes, accepted = ids.shape[1], 0, 0
    while ids.shape[1] - start < new_tokens:
        proposal = ids
        for _ in range(k):                                           # draft proposes k tokens, one at a time
            nxt = no_eos(draft(proposal).logits[:, -1]).argmax(-1, keepdim=True)
            proposal = torch.cat([proposal, nxt], dim=1)
        logits = no_eos(target(proposal).logits)                     # one target pass scores every position
        passes += 1
        choice = logits[:, ids.shape[1] - 1:].argmax(-1)             # target's own token at each position
        drafted = proposal[:, ids.shape[1]:]
        n = 0
        while n < k and drafted[0, n] == choice[0, n]:
            n += 1
        accepted += n
        ids = torch.cat([ids, drafted[:, :n], choice[:, n:n + 1]], dim=1)   # matches, then the target's correction
    return ids[:, :start + new_tokens], passes, accepted


@torch.no_grad()
def timed(fn, reps: int = 2) -> float:
    fn()
    best = float("inf")
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


if __name__ == "__main__":
    torch.set_num_threads(4)
    N = 48
    print(f"Part 1: manual speculative decoding, {N} new tokens per prompt, greedy\n")
    print(f"{'k':>3}{'target passes':>15}{'draft tokens accepted':>23}{'tokens per target pass':>24}{'same output':>13}")
    encoded = [tok(p + tok.eos_token, return_tensors="pt").input_ids for p in PROMPTS]
    gen = dict(max_new_tokens=N, min_new_tokens=N, do_sample=False, pad_token_id=tok.eos_token_id)
    reference = [target.generate(ids, attention_mask=torch.ones_like(ids), **gen) for ids in encoded]
    for k in (2, 4, 6):
        passes = accepted = same = 0
        for ids, ref in zip(encoded, reference):
            out, p, a = speculative_greedy(ids, N, k)
            passes, accepted, same = passes + p, accepted + a, same + torch.equal(out, ref)
        print(f"{k:>3}{passes:>15}{accepted:>14} of {passes * k:<6}{N * len(PROMPTS) / passes:>22.2f}"
              f"{same:>9}/{len(PROMPTS)}")
    print(f"\nPart 2: Hugging Face assisted generation vs plain generation (CPU, KV cache, {N} tokens)\n")
    plain = sum(timed(lambda ids=ids: target.generate(ids, attention_mask=torch.ones_like(ids), **gen))
                for ids in encoded)
    assisted = sum(timed(lambda ids=ids: target.generate(ids, attention_mask=torch.ones_like(ids),
                                                         assistant_model=draft, **gen)) for ids in encoded)
    total = N * len(PROMPTS)
    print(f"  plain     {total / plain:6.1f} tokens/s")
    print(f"  assisted  {total / assisted:6.1f} tokens/s   ({plain / assisted:.2f}x)")
