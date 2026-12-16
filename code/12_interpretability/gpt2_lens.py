"""Two first looks inside GPT-2: the logit lens and integrated gradients.

1. Logit lens (nostalgebraist, 2020): apply the final layer norm and the unembedding to
   the residual stream after each layer, as if the model stopped there. This shows at
   which layer the answer becomes the top prediction.

2. Integrated gradients (Sundararajan et al., 2017): attribute the logit of the answer to
   each input token by integrating gradients along a straight path from a baseline
   (all-zero token embeddings) to the real embeddings. Attributions sum to
   logit(input) - logit(baseline) ("completeness"), which the script checks. For
   comparison it also prints the last layer's attention from the final token, which is
   often shown as an explanation but is not one.
"""
import torch

from gpt2_utils import load, token_id

PROMPT = "The Eiffel Tower is located in the city of"
ANSWER = " Paris"


def logit_lens(model, tok, prompt, answer):
    ids = tok(prompt, return_tensors="pt").input_ids
    out = model(ids, output_hidden_states=True)
    target = token_id(tok, answer)
    rows = []
    hs = out.hidden_states                      # 13 tensors: embeddings, then after each block
    for layer, h in enumerate(hs):
        h_last = h[0, -1]
        normed = h_last if layer == len(hs) - 1 else model.transformer.ln_f(h_last)  # last is already normed
        logits = model.lm_head(normed)
        probs = logits.softmax(-1)
        rank = (logits > logits[target]).sum().item() + 1
        top = tok.decode(logits.argmax().item())
        rows.append((layer, top, rank, probs[target].item()))
    return rows


def integrated_gradients(model, tok, prompt, answer, steps=64):
    ids = tok(prompt, return_tensors="pt").input_ids
    target = token_id(tok, answer)
    emb = model.transformer.wte(ids).detach()
    baseline = torch.zeros_like(emb)
    total = torch.zeros_like(emb)
    with torch.enable_grad():
        for k in range(1, steps + 1):                       # right Riemann sum
            point = (baseline + k / steps * (emb - baseline)).requires_grad_(True)
            logit = model(inputs_embeds=point).logits[0, -1, target]
            total += torch.autograd.grad(logit, point)[0]
    attributions = ((emb - baseline) * total / steps).sum(-1)[0]
    f_x = model(inputs_embeds=emb).logits[0, -1, target].item()
    f_0 = model(inputs_embeds=baseline).logits[0, -1, target].item()
    tokens = [tok.decode(t) for t in ids[0]]
    return tokens, attributions, f_x, f_0


def last_layer_attention(model, tok, prompt):
    ids = tok(prompt, return_tensors="pt").input_ids
    att = model(ids, output_attentions=True).attentions[-1]   # [1, heads, seq, seq]
    return att[0, :, -1].mean(0)                               # average over heads, from the last token


if __name__ == "__main__":
    model, tok = load()
    print(f"Prompt: {PROMPT!r}   answer: {ANSWER!r}\n")
    print("Logit lens: what the residual stream predicts after each block (blocks numbered 0-11)")
    print(f"{'after':>6}  {'top token':<14}{'rank of Paris':>14}{'P(Paris)':>10}")
    for layer, top, rank, p in logit_lens(model, tok, PROMPT, ANSWER):
        name = "embed" if layer == 0 else str(layer - 1)
        print(f"{name:>6}  {top!r:<14}{rank:>14,}{p:>10.3f}")

    tokens, attr, f_x, f_0 = integrated_gradients(model, tok, PROMPT, ANSWER)
    att = last_layer_attention(model, tok, PROMPT)
    print("\nIntegrated gradients for the logit of ' Paris', and last-layer attention from the final token")
    print(f"{'token':<12}{'attribution':>12}{'attention':>11}")
    for t, a, w in zip(tokens, attr.tolist(), att.tolist()):
        print(f"{t!r:<12}{a:>12.2f}{w:>11.2f}")
    print(f"\nsum of attributions {attr.sum():.2f}; logit(input) - logit(baseline) = "
          f"{f_x:.2f} - {f_0:.2f} = {f_x - f_0:.2f}")
