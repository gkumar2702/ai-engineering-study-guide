"""GPU memory for serving an LLM: weights by precision, KV cache per token, and how many
concurrent requests fit. Checks the KV cache formula against a real cache from gpt2.
Run: python gpu_memory.py
Needs: pip install torch transformers   (for the gpt2 check; the calculator itself is plain Python)
"""
from dataclasses import dataclass

GB = 1e9


@dataclass
class Model:
    name: str
    params_b: float       # billions of parameters
    layers: int
    kv_heads: int         # key/value heads (fewer than query heads with grouped-query attention)
    head_dim: int

    def weights_gb(self, bytes_per_param: float) -> float:
        return self.params_b * 1e9 * bytes_per_param / GB

    def kv_bytes_per_token(self, bytes_per_value: float = 2) -> float:
        return 2 * self.layers * self.kv_heads * self.head_dim * bytes_per_value   # 2 = keys and values


# Qwen numbers come from the downloaded config.json and safetensors headers; Llama from Meta's published configs.
MODELS = [
    Model("Qwen2.5-3B", 3.09, 36, 2, 128),
    Model("Qwen3-4B", 4.02, 36, 8, 128),
    Model("Llama-3.1-8B", 8.03, 32, 8, 128),
    Model("Llama-3.1-70B", 70.6, 80, 8, 128),
]
PRECISION = {"FP16/BF16": 2, "INT8/FP8": 1, "INT4": 0.5}


def concurrency(model: Model, gpu_gb: float, weight_bytes: float, context_tokens: int,
                utilization: float = 0.9, overhead_gb: float = 2.0, gpus: int = 1) -> tuple[float, int]:
    """KV cache budget in GB and the number of sequences of context_tokens that fit in it.
    gpu_gb is the memory of all GPUs together; overhead_gb is needed on each of them.
    utilization 0.9 is a conservative share of GPU memory (vLLM's gpu_memory_utilization defaults to 1.0 with its
    extensible KV cache, on by default on CUDA and ROCm, and 0.92 otherwise); overhead covers activations and the
    CUDA context."""
    budget = gpu_gb * utilization - model.weights_gb(weight_bytes) - overhead_gb * gpus
    if budget <= 0:
        return budget, 0
    return budget, int(budget * GB // (model.kv_bytes_per_token() * context_tokens))


def check_against_gpt2() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    lm = AutoModelForCausalLM.from_pretrained("gpt2", torch_dtype=torch.float16)
    ids = tok("The quick brown fox jumps over the lazy dog. " * 20, return_tensors="pt").input_ids
    with torch.no_grad():
        cache = lm(ids, use_cache=True).past_key_values
    layers = cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else cache
    measured = sum(t.numel() * t.element_size() for layer in layers for t in layer)
    cfg = lm.config
    formula = Model("gpt2", 0.124, cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head).kv_bytes_per_token() * ids.shape[1]
    print(f"gpt2, {ids.shape[1]} tokens in FP16: measured KV cache {measured:,} bytes, formula {formula:,.0f} bytes")


if __name__ == "__main__":
    check_against_gpt2()
    print(f"\n{'Model':<15}{'FP16 weights':>13}{'INT8':>8}{'INT4':>8}{'KV per token':>14}{'KV for 8k tokens':>18}")
    for m in MODELS:
        print(f"{m.name:<15}{m.weights_gb(2):>10.1f} GB{m.weights_gb(1):>6.1f} GB{m.weights_gb(0.5):>6.1f} GB"
              f"{m.kv_bytes_per_token() / 1024:>10.0f} KiB{m.kv_bytes_per_token() * 8192 / GB:>14.2f} GB")
    mha = Model("Llama-3.1-8B if every head kept its own K and V", 8.03, 32, 32, 128)
    print(f"\nWithout grouped-query attention (32 KV heads instead of 8): {mha.kv_bytes_per_token() / 1024:.0f} KiB per token")
    print("\nConcurrent 4k-token requests that fit (90% of GPU memory, 2 GB overhead per GPU, FP16 KV cache):")
    for m, gpu, prec in [(MODELS[2], 24, "FP16/BF16"), (MODELS[2], 80, "FP16/BF16"), (MODELS[2], 24, "INT4"),
                         (MODELS[3], 80, "FP16/BF16"), (MODELS[3], 80, "INT4"), (MODELS[3], 160, "FP16/BF16"),
                         (MODELS[3], 320, "FP16/BF16")]:
        budget, n = concurrency(m, gpu, PRECISION[prec], 4096, gpus=max(1, gpu // 80))
        note = "does not fit" if n == 0 else f"{n:>4} requests"
        print(f"  {m.name:<14} {prec:<9} weights on {gpu:>3} GB{"" if gpu <= 80 else f" ({gpu // 80} GPUs)":<9}: KV budget {budget:6.1f} GB -> {note}")
