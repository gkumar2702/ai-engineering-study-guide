"""Linear probes and a steering vector for sentiment in GPT-2 small.

1. Probing: does the residual stream at each layer linearly encode whether a sentence is
   positive or negative? Train logistic regression on the last token's activation.
   The test set uses adjectives the probe never saw, so it cannot pass by memorising words.
   Half the sentences are negated ("was not great"), so the label depends on context.
   Control task (after Hewitt and Liang, 2019): give each sentence a random label and
   train the same probe. A probe that fits random labels on the training set shows that
   training accuracy alone proves nothing; only held-out accuracy counts.

2. Steering (activation addition, Turner et al. 2023; representation engineering,
   Zou et al. 2023): take the difference between the mean activation of positive and
   negative sentences at one layer, add a multiple of it to the residual stream while the
   model writes, and count positive and negative words in what it writes.
"""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from gpt2_utils import N_LAYERS, block_outputs, hooks, load, token_id

POS = ["wonderful", "excellent", "great", "fantastic", "delightful", "superb", "lovely", "brilliant",
       "amazing", "pleasant", "charming", "marvelous", "terrific", "outstanding", "enjoyable", "beautiful"]
NEG = ["terrible", "awful", "horrible", "dreadful", "boring", "disappointing", "miserable", "poor",
       "bad", "unpleasant", "disgusting", "mediocre", "annoying", "painful", "pathetic", "ugly"]
TEMPLATES = ["The movie was {}.", "Honestly, the food here is {}.", "I thought the concert was {}.",
             "Our hotel room was {}.", "The service today was {}.", "This book is {}.",
             "The weather this weekend was {}.", "My new phone is {}."]
PROMPTS = ["I went to the new restaurant downtown and", "Yesterday I watched a film that",
           "My trip to the city last week was", "The customer service call I had today",
           "When I opened the package, I"]
LEX_POS = set(POS) | {"good", "love", "loved", "best", "happy", "nice", "perfect", "fun", "enjoyed", "awesome"}
LEX_NEG = set(NEG) | {"worst", "hate", "hated", "sad", "angry", "broken", "rude", "waste", "never", "wrong"}


def dataset(adjs_pos, adjs_neg):
    """Each template with each adjective, plain and negated. 'not great' is negative, so
    the label cannot be read off the adjective alone."""
    sents, labels = [], []
    for t in TEMPLATES:
        for a in adjs_pos:
            sents += [t.format(a), t.format("not " + a)]
            labels += [1, 0]
        for a in adjs_neg:
            sents += [t.format(a), t.format("not " + a)]
            labels += [0, 1]
    return sents, np.array(labels)


def acts_at(model, tok, sents, pos=-1):
    """Residual stream after every block at one token position: [layers, n, 768].
    Sentences are run one at a time: GPT-2 has no padding-aware position ids."""
    rows = []
    for s in sents:
        outs = block_outputs(model, tok(s, return_tensors="pt").input_ids)
        rows.append(np.stack([o[0, pos].numpy() for o in outs]))
    return np.stack(rows, axis=1)


def probe(Xtr, ytr, Xte, yte):
    clf = LogisticRegression(max_iter=3000, C=0.1).fit(Xtr, ytr)
    return clf.score(Xtr, ytr), clf.score(Xte, yte)


def bag_of_embeddings(model, tok, sents):
    return np.stack([model.transformer.wte(tok(s, return_tensors="pt").input_ids)[0].mean(0).numpy()
                     for s in sents])


def steer_logit_diff(model, tok, layer, vector, coef):
    """Mean logit(' great') - logit(' terrible') at the end of each prompt, with steering."""
    g, b = token_id(tok, " great"), token_id(tok, " terrible")

    def hook(module, args, output):
        return (output[0] + coef * vector,) + tuple(output[1:])

    diffs = []
    with hooks(lambda: [model.transformer.h[layer].register_forward_hook(hook)]):
        for p in PROMPTS:
            logits = model(tok(p, return_tensors="pt").input_ids).logits[0, -1]
            diffs.append((logits[g] - logits[b]).item())
    return float(np.mean(diffs))


def generate(model, tok, prompt, layer=None, vector=None, coef=0.0, n=4, tokens=25, seed=0):
    ids = tok(prompt, return_tensors="pt").input_ids

    def hook(module, args, output):
        return (output[0] + coef * vector,) + tuple(output[1:])

    torch.manual_seed(seed)
    regs = (lambda: [model.transformer.h[layer].register_forward_hook(hook)]) if coef else (lambda: [])
    with hooks(regs):
        out = model.generate(ids.repeat(n, 1), do_sample=True, top_p=0.9, max_new_tokens=tokens,
                             pad_token_id=tok.eos_token_id)
    return [tok.decode(o[ids.shape[1]:]) for o in out]


def sentiment_score(texts):
    pos = neg = 0
    for t in texts:
        for w in t.lower().replace(".", " ").replace(",", " ").replace("!", " ").split():
            pos += w in LEX_POS
            neg += w in LEX_NEG
    return pos, neg


if __name__ == "__main__":
    model, tok = load()
    rng = np.random.default_rng(0)
    split = 10                                              # 10 adjectives of each kind for training
    tr_s, ytr = dataset(POS[:split], NEG[:split])
    te_s, yte = dataset(POS[split:], NEG[split:])
    A_tr, A_te = acts_at(model, tok, tr_s), acts_at(model, tok, te_s)
    ctr, cte = rng.integers(0, 2, len(ytr)), rng.integers(0, 2, len(yte))   # control: random labels

    print(f"{len(tr_s)} training sentences, {len(te_s)} test sentences with unseen adjectives; "
          "half of each are negated ('was not great')\n")
    print(f"{'layer':>6}{'sentiment train':>17}{'sentiment test':>16}{'random labels train':>21}{'random labels test':>20}")
    for l in range(N_LAYERS):
        a, b = probe(A_tr[l], ytr, A_te[l], yte)
        c, d = probe(A_tr[l], ctr, A_te[l], cte)
        print(f"{l:>6}{a:>17.0%}{b:>16.0%}{c:>21.0%}{d:>20.0%}")
    _, bag = probe(bag_of_embeddings(model, tok, tr_s), ytr, bag_of_embeddings(model, tok, te_s), yte)
    print(f"{'bag of word embeddings (no context)':<39}{bag:>16.0%}")

    layer = 8
    plain_pos = [t.format(a) for t in TEMPLATES for a in POS]
    plain_neg = [t.format(a) for t in TEMPLATES for a in NEG]
    vec = torch.tensor(acts_at(model, tok, plain_pos, -2)[layer].mean(0) -
                       acts_at(model, tok, plain_neg, -2)[layer].mean(0))     # at the adjective token
    print(f"\nSteering vector: mean(positive) - mean(negative) at the adjective, layer {layer}, norm {vec.norm():.1f}")
    print(f"{'coefficient':>12}{'logit diff great-terrible':>27}{'positive words':>16}{'negative words':>16}   example")
    for coef in [-4.0, -2.0, 0.0, 2.0, 4.0]:
        ld = steer_logit_diff(model, tok, layer, vec, coef)
        texts = [t for i, p in enumerate(PROMPTS) for t in generate(model, tok, p, layer, vec, coef, n=8, seed=i)]
        pos, neg = sentiment_score(texts)
        example = texts[0].replace("\n", " ").strip()[:55]
        print(f"{coef:>12.0f}{ld:>27.2f}{pos:>16}{neg:>16}   {example!r}")
