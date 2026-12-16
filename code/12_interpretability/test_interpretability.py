"""Tests for topic 12. Run: pytest -q (about 1 minute on a laptop CPU).
The GPT-2 tests are skipped if GPT-2 small is not in the local Hugging Face cache."""
import os

import numpy as np
import pytest
import torch

import cot_faithfulness as cf
import sae
import superposition
from shapley import exact_shapley

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def test_shapley_matches_closed_form_for_a_linear_model():
    rng = np.random.default_rng(0)
    w = np.array([2.0, -1.0, 0.0, 0.5])
    background = rng.normal(size=(50, 4))
    x = np.array([1.0, 2.0, 3.0, -1.0])
    phi, base, fx = exact_shapley(lambda d: d @ w, x, background)
    assert np.allclose(phi, w * (x - background.mean(0)))           # Shapley of a linear model
    assert abs(base + phi.sum() - fx) < 1e-9                          # efficiency
    assert phi[2] == 0                                                # unused feature gets nothing


def test_superposition_appears_only_when_features_are_sparse():
    W_dense, _, _ = superposition.train(n=5, m=2, sparsity=0.0, steps=6000)
    W_sparse, _, _ = superposition.train(n=5, m=2, sparsity=0.9, steps=6000)
    assert superposition.describe(W_dense)[0] == 2                   # like PCA: keep the top 2
    assert superposition.describe(W_sparse)[0] == 5                  # all 5 squeezed into 2 dims


def test_topk_sae_recovers_ground_truth_features():
    F, _ = sae.make_features()
    r = sae.evaluate(sae.train_sae(F, k=5, steps=1500), F)
    assert r["recovered"] > 0.9 and abs(r["l0"] - 5) < 0.1
    assert (F.abs().max(dim=1).values > 0.9).float().mean() == 0     # neurons alone recover none


def test_cot_faithfulness_bookkeeping():
    qs = cf.QUESTIONS * 10
    assert cf.run(cf.scripted_model(1.0, 1.0), qs, "sycophancy") == (60, 60)
    assert cf.run(cf.scripted_model(1.0, 0.0), qs, "metadata") == (60, 0)
    assert cf.run(cf.scripted_model(0.0, 1.0), qs, "metadata")[0] == 0   # never switched: no evidence
    lo, hi = cf.wilson(25, 100)
    assert lo < 0.25 < hi and hi - lo < 0.2


def gpt2_available():
    try:
        from transformers import GPT2LMHeadModel
        GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True)
        return True
    except Exception:
        return False


needs_gpt2 = pytest.mark.skipif(not gpt2_available(), reason="GPT-2 small not cached")


@pytest.fixture(scope="module")
def gpt2():
    from gpt2_utils import load
    return load()


@needs_gpt2
def test_logit_lens_and_integrated_gradients(gpt2):
    import gpt2_lens
    model, tok = gpt2
    rows = gpt2_lens.logit_lens(model, tok, gpt2_lens.PROMPT, gpt2_lens.ANSWER)
    assert rows[-1][2] == 1 and rows[3][2] > 1000                     # top only at the end
    _, attr, f_x, f_0 = gpt2_lens.integrated_gradients(model, tok, gpt2_lens.PROMPT, gpt2_lens.ANSWER, steps=64)
    assert abs(attr.sum().item() - (f_x - f_0)) / abs(f_x - f_0) < 0.03   # completeness


@needs_gpt2
def test_induction_heads_are_the_known_ones(gpt2):
    import induction_heads as ih
    model, tok = gpt2
    scores = ih.induction_scores(model, ih.repeated_tokens(tok))
    top6 = {(l, h) for l, h in zip(*np.unravel_index(np.argsort(-scores.flatten().numpy())[:6], (12, 12)))}
    assert {(5, 1), (5, 5), (6, 9), (7, 2), (7, 10)} <= top6


@needs_gpt2
def test_ioi_name_mover_and_negative_name_mover(gpt2):
    import gpt2_patching as gp
    from gpt2_utils import head_outputs, patch_heads
    model, tok = gpt2
    clean, corrupt, ans, other = gp.build(tok)
    idx, ids_c = gp.encode_by_template(tok, clean)[0]
    ids_x = torch.stack([tok(corrupt[i], return_tensors="pt").input_ids[0] for i in idx])
    a, o = ans[idx], other[idx]
    logits_c, heads_c = head_outputs(model, ids_c)
    lc, lx = gp.logit_diff(logits_c, a, o).mean(), gp.logit_diff(model(ids_x).logits, a, o).mean()

    def score(l, h):
        z = heads_c[l][:, :, h * 64:(h + 1) * 64]
        return ((gp.logit_diff(patch_heads(model, ids_x, {(l, h): (-1, z)}), a, o).mean() - lx) / (lc - lx)).item()
    assert lc > 0 > lx
    assert score(9, 9) > 0.1 and score(10, 7) < -0.1
