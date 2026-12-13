"""Direct Preference Optimization (DPO) from scratch on opt-125m, after supervised fine-tuning (SFT).

Scenario: historical agent replies are a mix of helpful and unhelpful ones. SFT on all of them teaches the
model to imitate both. Preference pairs (prompt, chosen = helpful, rejected = unhelpful) then train the SFT
model with DPO, using the SFT model as the frozen reference:
    loss = -log sigmoid( beta * [ (log pi(chosen) - log ref(chosen)) - (log pi(rejected) - log ref(rejected)) ] )
beta sets how far the policy may move from the reference. The alternative baseline is SFT on the chosen
replies only, which needs the same labels.
Measured on held-out prompts (new phrasings): the share of sampled replies that are unhelpful or that state
the order id, DPO's reward accuracy, log-probability changes, and perplexity on unrelated text (drift).
Run: python dpo.py      (about 4 minutes on an Apple M3 CPU)
Needs: pip install torch transformers scipy
"""
import copy
import random

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from finetune import DEVICE, NAME, apply_lora, merge_lora, perplexity, tok

QUESTIONS = {"train": ["where is my order {id}?", "has {id} shipped?", "can I return {id}?", "cancel {id} please",
                       "my order {id} is late", "I want a refund for {id}"],
             "eval": ["any news on {id}?", "{id} hasn't arrived, what's going on?"]}
CHOSEN = ["I've checked order {id}: it ships today and arrives in 2 days.",
          "Order {id} is on its way and should arrive by Friday.",
          "I've looked up {id}. I'll start that for you now and email the details."]
REJECTED = ["Please check the website.", "I can't help with that.", "Contact support."]
ALL = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")


def pairs(split: str, n: int, seed: int):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        oid = f"{rng.choice('ABCDEFGH')}{rng.randint(1000, 9999)}"
        out.append((f"Customer: {rng.choice(QUESTIONS[split]).format(id=oid)}\nAgent:",
                    " " + rng.choice(CHOSEN).format(id=oid), " " + rng.choice(REJECTED), oid))
    return out


def seq_logprob(model, prompts, replies) -> torch.Tensor:
    """Sum of log-probabilities of each reply's tokens (plus end-of-sequence) given its prompt."""
    p_ids = [tok(p).input_ids for p in prompts]
    r_ids = [tok(r, add_special_tokens=False).input_ids + [tok.eos_token_id] for r in replies]
    width = max(len(a) + len(b) for a, b in zip(p_ids, r_ids))
    ids = torch.full((len(prompts), width), tok.pad_token_id)
    mask = torch.zeros_like(ids)
    resp = torch.zeros_like(ids, dtype=torch.bool)
    for k, (a, b) in enumerate(zip(p_ids, r_ids)):
        ids[k, :len(a) + len(b)] = torch.tensor(a + b)
        mask[k, :len(a) + len(b)] = 1
        resp[k, len(a):len(a) + len(b)] = True
    ids, mask, resp = ids.to(DEVICE), mask.to(DEVICE), resp.to(DEVICE)
    logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
    lp = torch.log_softmax(logits.float(), dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return (lp * resp[:, 1:]).sum(dim=1)


def sft(model, examples, epochs=3, batch=8, lr=5e-4):
    """examples: (prompt, reply). Next-token loss on the reply tokens only."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    rng = random.Random(0)
    for _ in range(epochs):
        rng.shuffle(examples)
        for i in range(0, len(examples), batch):
            chunk = examples[i:i + batch]
            lp = seq_logprob(model, [c[0] for c in chunk], [c[1] for c in chunk])
            n_tok = sum(len(tok(c[1], add_special_tokens=False).input_ids) + 1 for c in chunk)
            (-lp.sum() / n_tok).backward()
            opt.step()
            opt.zero_grad()


def dpo(policy, ref, data, beta, epochs=3, batch=8, lr=1e-4):
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    rng = random.Random(0)
    for _ in range(epochs):
        rng.shuffle(data)
        for i in range(0, len(data), batch):
            chunk = data[i:i + batch]
            prompts, chosen, rejected = [c[0] for c in chunk], [c[1] for c in chunk], [c[2] for c in chunk]
            pc, pr = seq_logprob(policy, prompts, chosen), seq_logprob(policy, prompts, rejected)
            with torch.no_grad():
                rc, rr = seq_logprob(ref, prompts, chosen), seq_logprob(ref, prompts, rejected)
            loss = -F.logsigmoid(beta * ((pc - rc) - (pr - rr))).mean()
            loss.backward()
            opt.step()
            opt.zero_grad()


@torch.no_grad()
def report(label, model, ref, data, samples: int = 3):
    model.eval()
    prompts, chosen, rejected = [d[0] for d in data], [d[1] for d in data], [d[2] for d in data]
    pc, pr = seq_logprob(model, prompts, chosen), seq_logprob(model, prompts, rejected)
    rc, rr = seq_logprob(ref, prompts, chosen), seq_logprob(ref, prompts, rejected)
    torch.manual_seed(0)
    enc = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
    out = model.generate(**enc, max_new_tokens=25, do_sample=True, temperature=1.0, top_p=1.0,
                         num_return_sequences=samples, pad_token_id=tok.pad_token_id)
    gens = [tok.decode(s, skip_special_tokens=True).split("\n")[0].strip() for s in out[:, enc.input_ids.shape[1]:]]
    ids = [d[3] for d in data for _ in range(samples)]
    unhelpful = sum(any(r.strip().rstrip(".") in g for r in REJECTED) for g in gens) / len(gens)
    states_id = sum(i in g for i, g in zip(ids, gens)) / len(gens)
    print(f"{label:<30}{unhelpful:>10.0%}{states_id:>11.0%}{((pc - rc) > (pr - rr)).float().mean().item():>12.0%}"
          f"{(pc - rc).mean().item():>9.1f}{(pr - rr).mean().item():>9.1f}{perplexity(model):>9.1f}   {gens[0][:44]!r}",
          flush=True)


if __name__ == "__main__":
    torch.manual_seed(0)
    train_pairs, eval_pairs = pairs("train", 240, 0), pairs("eval", 60, 1)
    rng = random.Random(1)
    history = [(p, c if rng.random() < 0.5 else r) for p, c, r, _ in train_pairs]   # half helpful, half not
    base = AutoModelForCausalLM.from_pretrained(NAME).to(DEVICE).eval()

    mixed = apply_lora(copy.deepcopy(base), ALL).to(DEVICE).train()
    sft(mixed, list(history))
    ref = merge_lora(mixed).eval()                       # the SFT model, frozen: DPO's reference and starting point
    for p in ref.parameters():
        p.requires_grad_(False)

    print(f"{len(train_pairs)} training pairs, {len(eval_pairs)} held-out prompts with new phrasings; LoRA r=8, "
          f"3 samples per prompt at temperature 1")
    print("Log-probability changes and reward accuracy are relative to the SFT-on-history model.\n")
    print(f"{'Model':<30}{'unhelpful':>10}{'states id':>11}{'reward acc':>12}{'chosen':>9}{'rejected':>9}{'perplex.':>9}"
          f"   first sample")
    report("base model", base, ref, eval_pairs)
    report("SFT on history (reference)", ref, ref, eval_pairs)

    good = apply_lora(copy.deepcopy(base), ALL).to(DEVICE).train()
    sft(good, [(p, c) for p, c, _, _ in train_pairs])
    report("SFT on chosen replies only", good, ref, eval_pairs)
    del good

    for label, beta, lr in [("SFT + DPO, beta 0.1", 0.1, 1e-4), ("SFT + DPO, beta 0.5", 0.5, 1e-4)]:
        policy = apply_lora(copy.deepcopy(ref), ALL).to(DEVICE).train()
        dpo(policy, ref, list(train_pairs), beta, lr=lr)
        report(label, policy, ref, eval_pairs)
        del policy
