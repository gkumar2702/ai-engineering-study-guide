"""Real model and tokenizer data for the graphs. Writes model_figures.json.

Needs torch, transformers and tiktoken (not in the video environment), so the result is saved.
SmolLM2 is published under the Apache 2.0 licence, which allows its output to be used in a public video.
"""
import json
import os
from pathlib import Path

import numpy as np
import tiktoken
import torch

os.environ.setdefault("HF_HUB_CACHE", str(Path.home() / ".cache/ai-engineering-videos/hf"))
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME, PROMPT, OTHER = "HuggingFaceTB/SmolLM2-135M", "The river bank was very", "The savings bank was very"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, attn_implementation="eager", torch_dtype=torch.float32).eval()


def run(text):
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        return ids[0], model(ids, output_attentions=True, output_hidden_states=True)


def top(text, n=8):
    _, out = run(text)
    logits = out.logits[0, -1].double()
    p = torch.softmax(logits, -1)
    best = torch.topk(p, n).indices
    full = {}
    for t in (0.5, 1.0, 1.5):
        q = torch.softmax(logits / t, -1)
        s = torch.sort(q, descending=True).values
        full[str(t)] = {"top": q[best].tolist(), "top_p_90": int((torch.cumsum(s, 0) < 0.9).sum()) + 1}
    return {"tokens": [tok.decode([i]) for i in best.tolist()], "p": p[best].tolist(), "by_temp": full, "vocab": len(p)}


# Greedy continuation, one token at a time
text, steps = PROMPT, []
for _ in range(6):
    t = top(text, 5)
    steps.append({"text": text, "tokens": t["tokens"], "p": t["p"]})
    text += t["tokens"][0]

# Attention from "bank" and the map of one head, chosen as the head where "bank" looks most at "river"
ids, out = run(PROMPT)
words = [tok.decode([i]) for i in ids.tolist()]
b, r = next(i for i, w in enumerate(words) if "bank" in w), next(i for i, w in enumerate(words) if "river" in w)
att = torch.stack(out.attentions)[:, 0]                     # layer, head, seq, seq
layer, head = divmod(int(att[:, :, b, r].argmax()), att.shape[1])

# Does that head look at the previous token in other text too? Counts tokens whose largest weight is on it
OTHER_TEXTS = [OTHER, "My sister bought a red bicycle and rode it to school yesterday",
               "Photosynthesis turns sunlight, water and carbon dioxide into sugar", "def add(a, b): return a + b",
               "Later that evening the committee rejected every proposal without discussion"]
maps = [run(t)[1].attentions[layer][0, head] for t in OTHER_TEXTS]
previous = [int(m[j].argmax()) == j - 1 for m in maps for j in range(1, len(m))]

# The vector of "bank" in two sentences: cosine similarity before the first block and after each block
other = run(OTHER)[1]
similarity = [float(torch.cosine_similarity(x[0, b], y[0, b], 0)) for x, y in zip(out.hidden_states, other.hidden_states)]

# Token embeddings of a few words, projected to 2D with PCA
groups = {"animals": ["dog", "cat", "horse", "cow", "pig"], "numbers": ["two", "three", "four", "five", "six"],
          "countries": ["France", "Germany", "Spain", "Italy", "Japan"]}
E = model.get_input_embeddings().weight.detach().numpy()
names, vecs, kinds = [], [], []
for g, ws in groups.items():
    for w in ws:
        i = tok(" " + w, add_special_tokens=False).input_ids
        assert len(i) == 1, w
        names.append(w); vecs.append(E[i[0]]); kinds.append(g)
X = np.array(vecs); X = X - X.mean(0)
_, s, vt = np.linalg.svd(X, full_matrices=False)
xy = X @ vt[:2].T

# The same sentence in several languages, two tokenizers
SENT = {"English": "Please send me the invoice for last month.",
        "Spanish": "Por favor, envíame la factura del mes pasado.",
        "German": "Bitte schicken Sie mir die Rechnung für den letzten Monat.",
        "Hindi": "कृपया मुझे पिछले महीने का चालान भेजें।",
        "Tamil": "கடந்த மாத விலைப்பட்டியலை எனக்கு அனுப்பவும்."}
langs = {enc: {k: len(tiktoken.get_encoding(enc).encode(v)) for k, v in SENT.items()} for enc in ("cl100k_base", "o200k_base")}
o = tiktoken.get_encoding("o200k_base")
splits = {w: [o.decode([i]) for i in o.encode(w)] for w in (" strawberry", " hydroxychloroquine", "How many r's are in strawberry?", "The river bank was very")}

data = {"model": NAME, "prompt": PROMPT, "vocab": len(tok), "ids": ids.tolist(), "next": top(PROMPT), "other": top(OTHER), "similarity": similarity, "steps": steps,
        "attention": {"words": words, "layer": layer, "head": head, "map": att[layer, head].tolist(),
                      "previous": [sum(previous), len(previous)]},
        "embeddings": {"names": names, "kinds": kinds, "xy": xy.tolist(), "explained": float((s[:2] ** 2).sum() / (s ** 2).sum()),
                       "dim": E.shape[1]},
        "languages": langs, "sentences": SENT, "splits": splits, "strawberry_id": o.encode(" strawberry")}
Path(__file__).with_name("model_figures.json").write_text(json.dumps(data, indent=1, ensure_ascii=False))
