"""Tests for the fine-tuning code: pytest -q test_finetune.py"""
import json
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from data import TEMPLATES, generate
from finetune import INT4_LEVELS, LoRALinear, apply_lora, merge_lora, nf4_levels, quantize_4bit
from memory import FULL, MODELS, plan

BNB_NF4 = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
           -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
           0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
           0.7229568362236023, 1.0]                     # the NF4 table in bitsandbytes


def test_lora_starts_as_the_base_layer_and_merges_exactly():
    torch.manual_seed(0)
    base = nn.Linear(32, 16)
    lora = LoRALinear(base, r=4, alpha=8)
    x = torch.randn(5, 32)
    assert torch.allclose(lora(x), base(x))                       # B = 0 at the start
    lora.B.data.normal_()
    assert torch.allclose(lora(x), lora.merged()(x), atol=1e-5)  # folding B A into W gives the same output


def test_apply_lora_trains_only_adapters_and_merge_removes_them():
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 8))
    model[0].q_proj = nn.Linear(64, 64)
    apply_lora(model, ("q_proj",), r=4)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable == ["0.q_proj.A", "0.q_proj.B"]
    merge_lora(model)
    assert not any(isinstance(m, LoRALinear) for m in model.modules())


def test_nf4_levels_match_bitsandbytes():
    assert torch.allclose(nf4_levels(), torch.tensor(BNB_NF4), atol=1e-6)


def test_nf4_rounds_normal_weights_better_than_even_levels():
    w = torch.randn(64 * 1000, generator=torch.Generator().manual_seed(0))
    nf4 = (quantize_4bit(w, nf4_levels()) - w).pow(2).mean()
    even = (quantize_4bit(w, INT4_LEVELS) - w).pow(2).mean()
    assert nf4 < even


def test_quantize_model_keeps_the_output_layer_and_embedding():
    from finetune import NAME, AutoModelForCausalLM, quantize_model
    model = AutoModelForCausalLM.from_pretrained(NAME)
    emb = model.get_input_embeddings().weight.clone()
    q_proj = model.model.decoder.layers[0].self_attn.q_proj.weight.clone()
    quantize_model(model, nf4_levels())
    assert torch.equal(model.get_input_embeddings().weight, emb)
    assert not torch.equal(model.model.decoder.layers[0].self_attn.q_proj.weight, q_proj)


def test_order_id_in_label_appears_verbatim_in_text():
    for row in generate("train", 50, 0) + generate("eval", 20, 1):
        oid = json.loads(row["target"])["order_id"]
        assert oid is None or oid in row["text"]                 # catches str.capitalize() lowercasing the id


def test_eval_templates_are_not_training_templates():
    for t in TEMPLATES.values():
        assert not set(t["train"]) & set(t["eval"])


def test_memory_rules():
    assert FULL == 16
    small, large = (plan(m) for m in MODELS)
    assert small["QLoRA r=16"] < small["LoRA r=16"] < small["full fine-tuning"]
    assert large["QLoRA r=16"] < 48                              # 70B QLoRA fits a 48 GB GPU before activations


def test_dpo_loss_is_log2_when_policy_equals_reference():
    pc = pr = rc = rr = torch.tensor([-12.0, -30.0])
    loss = -F.logsigmoid(0.1 * ((pc - rc) - (pr - rr))).mean()
    assert loss.item() == pytest.approx(math.log(2))
