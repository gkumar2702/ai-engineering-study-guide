# YouTube text

**Title:** LLM Deployment Explained: GPU Memory, Batching, Scaling and Safe Releases

**Description:**

A model that works on your laptop isn't a service yet. This lesson follows an online shop from one user to thousands: when an API is cheaper than your own GPUs, why a model can fit on a GPU and still serve only six requests, how batching works, what happens to a model when its weights are stored with 4 bits, how a small model helps a large one to write faster, what a five-minute server start does to your customers, how to release a new version without breaking anything, and what to watch when it runs.

It helps to know lesson 1 (how a language model works). Lessons 4 (evals) and 6 (system design) are mentioned too.

Lesson 8 of 12. All lessons in order: https://www.youtube.com/playlist?list=PLIggSWRWr4Yc
Study guide with notes, code and tests: https://github.com/gkumar2702/ai-engineering-study-guide

Chapters:
0:00 What deployment means
1:31 API or your own GPUs?
4:46 Does it fit on the GPU?
7:25 Serving many people at once
11:20 Smaller weights
14:02 Writing faster with a second model
16:44 The parts of a service
19:18 When more people come
22:25 Changing it without breaking it
25:31 Changes that you didn't make
28:56 Watching the service
32:12 One bad evening, and a recap

The measurements were made for this lesson on one laptop (Apple M3, 8 GB) with the SmolLM2 models from Hugging Face, which have an open licence (Apache 2.0). Your numbers will be different, so measure your own system. The comparison of batching methods, the sale with autoscaling, and the 500 releases are simulations. The GPU price (4.50 dollars an hour), 10 requests a second, and the cost of a person are assumptions. API prices are Claude Haiku 5.5 and Claude Sonnet 5.6, December 2026.

Sources:
Claude prices: https://platform.claude.com/docs/en/about-claude/pricing
Claude model IDs and versions: https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions
Claude model deprecations: https://platform.claude.com/docs/en/about-claude/model-deprecations
Gemini model versions: https://aistudio.google.com/docs/models
vLLM: https://docs.vllm.ai/en/latest/getting_started/quickstart/
PagedAttention (Kwon et al.): https://arxiv.org/abs/2309.06180
Speculative decoding (Leviathan et al.): https://arxiv.org/abs/2211.17192
Speculative sampling (Chen et al.): https://arxiv.org/abs/2302.01318
GPTQ: https://arxiv.org/abs/2210.17323
AWQ: https://arxiv.org/abs/2306.00978
Pickle files and security, Hugging Face: https://huggingface.co/docs/hub/security-pickle
Autoscaling in Kubernetes: https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/
Canary releases, Google SRE workbook: https://sre.google/workbook/canarying-releases/
Service level objectives, Google SRE book: https://sre.google/sre-book/service-level-objectives/
Three infrastructure bugs, Anthropic: https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues
How is ChatGPT's behavior changing over time? (Chen et al.): https://arxiv.org/abs/2307.09009
Population stability index: https://arize.com/glossary/population-stability-index-psi/
Energy of a Gemini text prompt, Google: https://arxiv.org/abs/2508.15734
Where Do the Joules Go? (ML.ENERGY): https://arxiv.org/abs/2601.22076
Models used in the tests: https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct

Voice: Kokoro (Apache 2.0). The narration is a synthetic voice.

**Tags:** LLM deployment, vLLM, GPU memory, KV cache, continuous batching, quantization, speculative decoding, autoscaling, canary release, MLOps, LLMOps, AI engineering
