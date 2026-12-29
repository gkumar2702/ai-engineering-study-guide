# YouTube text

**Title:** LLM Basics: How a Large Language Model Works, Step by Step

**Description:**

Why can an output token cost five times as much as an input token? And why can the same prompt give different answers at temperature 0? This lesson answers both. It follows one short sentence through the whole process: tokens, embeddings, attention, sampling and the KV cache. It then covers prompts, chat templates, JSON output, function calling, training and cost.

For people who know some Python and basic statistics. No LLM background needed.

Lesson 1 of 12. All lessons in order: https://www.youtube.com/playlist?list=PLIggSWRWr4Yc
Study guide with notes, code and tests: https://github.com/gkumar2702/ai-engineering-study-guide

Chapters:
0:00 What an LLM does
2:22 Tokens
5:42 Embeddings and position
8:37 Attention
13:42 Choosing the next token
17:39 The KV cache and speed
23:40 Controlling the output
27:18 Training and cost
31:18 Common mistakes and recap

Real model output in the graphs is from SmolLM2-135M (Hugging Face, Apache 2.0) and OpenAI's public tokenizers. Graphs marked "example" or "simulated" are illustrations. Speed and memory figures are calculated for Llama 3 8B on an NVIDIA H100, not measured. Claude prices and API behaviour were checked on 26 December 2026 and may change.

Sources:
Attention Is All You Need: https://arxiv.org/abs/1706.03762
RoPE: https://arxiv.org/abs/2104.09864
Grouped-query attention: https://arxiv.org/abs/2305.13245
The Llama 3 models: https://arxiv.org/abs/2407.21783
Llama 3 prompt format: https://dev.meta.ai/llama/docs/model-cards-and-prompt-formats/meta-llama-3/
SmolLM2: https://huggingface.co/HuggingFaceTB/SmolLM2-135M
DeepSeek-V3 (mixture of experts): https://arxiv.org/abs/2412.19437
Speculative decoding: https://arxiv.org/abs/2211.17192
NVIDIA H100: https://www.nvidia.com/en-us/data-center/h100/
Lost in the Middle: https://arxiv.org/abs/2307.03172
Nondeterminism in LLM inference: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
Why Language Models Hallucinate: https://arxiv.org/abs/2509.04664
Fine-tuning or retrieval: https://arxiv.org/abs/2312.05934
Claude pricing: https://platform.claude.com/docs/en/about-claude/pricing
Claude structured outputs: https://platform.claude.com/docs/en/build-with-claude/structured-outputs
Claude API version 2026-10-21: https://platform.claude.com/docs/en/api/migration-2026-10-21
Claude thinking tokens and pricing: https://platform.claude.com/docs/en/build-with-claude/thinking/pricing

The narration is computer-generated (Kokoro).

**Tags:** LLM, large language model, AI engineering, transformer, attention, tokenization, BPE, embeddings, RoPE, KV cache, temperature, top-p, structured output, function calling
