"""Numbers shown on screen: the guide's own code, the saved experiments and simple calculations."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "code/09_finetuning"))
import judge_overoptimization as jo
import memory as mem
import model_collapse as mc
import rl_env

DATA = json.loads((HERE / "finetune_figures.json").read_text())


def lora() -> dict:
    n, r = 4096, 16
    m = mem.MODELS[0]
    return {"matrix": n * n, "r": r, "adapter": 2 * n * r, "share": 100 * 2 * r / n, "by_rank": [[k, 2 * n * k] for k in (4, 8, 16, 32, 64)],
            "model_params": m.params_b, "model_adapter": m.lora_params(r), "model_share": 100 * m.lora_params(r) / (m.params_b * 1e9),
            "file_mb": m.lora_params(r) * 2 / 1e6, "model_file_gb": m.params_b * 2}


def memory() -> dict:
    out = {}
    for k, m in zip(("8B", "70B"), mem.MODELS):
        p = mem.plan(m)
        out[k] = {"full": p["full fine-tuning"], "lora": p["LoRA r=16"], "qlora": p["QLoRA r=16"]}
    p = mem.MODELS[0].params_b
    out["parts"] = {"weights": 2 * p, "gradients": 2 * p, "precise copy": 4 * p, "optimizer": 8 * p}
    return out


def collapse() -> dict:
    """Share of the 2,000 words that the model can still produce, by generation."""
    return {"words": mc.VOCAB, "modes": {m: [round(float(h[0]), 4) for h in mc.run(m)] for m in ("replace", "replace, top-p", "accumulate", "keep 20% real")}}


def judge() -> dict:
    """The same calls in the same order as in the guide's script, so the numbers are the same."""
    rng = np.random.default_rng(0)
    slope = jo.estimate_length_bias(rng)
    rows = []
    for n in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        true, score, pad = jo.candidates(rng, 4000, n)
        t, s, p = jo.best_of_n(score, true, pad)
        c, _, _ = jo.best_of_n(score - slope * pad, true, pad)
        rows.append({"n": n, "score": round(float(s), 3), "true": round(float(t), 3), "padding": round(float(p), 3), "corrected": round(float(c), 3)})
    return {"slope": round(float(slope), 3), "rows": rows}


def sql() -> dict:
    """Share of the 8 questions that each policy is paid for, in five versions of the environment."""
    return {b: {p: rl_env.pass_rate(env, f) for p, f in rl_env.POLICIES.items()} for b, env in rl_env.BUILDS.items()}


def advantage(right=1, group=8) -> dict:
    """GRPO: reward minus the mean of the group."""
    return {"right": 1 - right / group, "wrong": -right / group}


FIGURES = {"lora": lora(), "memory": memory(), "collapse": collapse(), "judge": judge(), "sql": sql(), "advantage": advantage(), **DATA}

if __name__ == "__main__":
    print(json.dumps({k: v for k, v in FIGURES.items() if k not in DATA}, indent=1))
