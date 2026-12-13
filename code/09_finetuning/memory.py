"""GPU memory to fine-tune a model: full fine-tuning vs LoRA vs QLoRA (weights, gradients, optimizer states;
activations depend on batch size and sequence length and are left out).
Run: python memory.py
"""
from dataclasses import dataclass

GB = 1e9


@dataclass
class Arch:
    name: str
    params_b: float
    layers: int
    hidden: int
    kv_dim: int            # key/value heads x head dimension
    intermediate: int      # MLP width

    def lora_params(self, r: int) -> int:
        """Adapters on q, k, v, o and the three MLP matrices of every layer: r x (inputs + outputs) each."""
        h, kv, f = self.hidden, self.kv_dim, self.intermediate
        per_layer = (h + h) + (h + kv) * 2 + (h + h) + 3 * (h + f)
        return r * per_layer * self.layers


# Llama 3.1 published configs
MODELS = [Arch("Llama-3.1-8B", 8.03, 32, 4096, 1024, 14336), Arch("Llama-3.1-70B", 70.6, 80, 8192, 1024, 28672)]

# bytes per parameter
FULL = 2 + 2 + 4 + 4 + 4      # BF16 weights + BF16 gradients + FP32 master weights + Adam first and second moments
FROZEN_BF16 = 2
FROZEN_NF4 = 0.5 + 0.127 / 8  # 4-bit weights + quantization constants with double quantization (QLoRA paper)
ADAPTER = FULL                # adapters are trained like a full model, but there are few of them


def plan(m: Arch, r: int = 16) -> dict:
    p = m.params_b * 1e9
    a = m.lora_params(r)
    return {"full fine-tuning": p * FULL / GB,
            f"LoRA r={r}": (p * FROZEN_BF16 + a * ADAPTER) / GB,
            f"QLoRA r={r}": (p * FROZEN_NF4 + a * ADAPTER) / GB,
            "adapter params": a}


if __name__ == "__main__":
    print("Memory for weights, gradients and optimizer states (activations not included)\n")
    for m in MODELS:
        res = plan(m)
        a = res.pop("adapter params")
        print(f"{m.name}: LoRA adapters r=16 on all linear layers = {a / 1e6:.0f}M parameters "
              f"({a / (m.params_b * 1e9):.2%} of the model), adapter file {a * 2 / 1e6:.0f} MB in BF16")
        for k, v in res.items():
            fits = next((f"fits on one {g} GB GPU" for g in (24, 48, 80) if v < g * 0.85), f"needs {v / 80 / 0.85:.1f}+ 80 GB GPUs")
            print(f"  {k:<18}{v:>8.1f} GB   {fits}")
        print()
