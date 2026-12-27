# 8. Deployment

Deployment questions cover two paths: calling a hosted model through an API, or running an open model on your own GPUs. Self-hosting interviews go into how inference works on a GPU: why decoding is limited by memory bandwidth, what fills GPU memory (weights and the KV cache), and the techniques serving engines use to get more out of each GPU (continuous batching, PagedAttention, prefix caching, quantization, speculative decoding). Both paths share the operational questions: autoscaling and cold starts, versioning, shadow and canary releases, latency SLOs, drift and cost monitoring.

**[Study guide for this topic](study-guides/08-deployment.md)** · [← Back to contents](README.md) · Previous: [← 7. AI security](07-ai-security.md) · Next: [9. Fine-tuning →](09-fine-tuning.md)

## Contents

- [8.1 API or self-hosting](#81-api-or-self-hosting)
- [8.2 Serving stack](#82-serving-stack)
- [8.3 Key concepts](#83-key-concepts)
- [8.4 GPU memory and the formulas behind it](#84-gpu-memory-and-the-formulas-behind-it)
- [8.5 Inference optimizations](#85-inference-optimizations)
- [8.6 Serving engines and platforms](#86-serving-engines-and-platforms)
- [8.7 Scaling: autoscaling, cold starts, regions](#87-scaling-autoscaling-cold-starts-regions)
  - [Electricity and power](#electricity-and-power)
- [8.8 Releasing models safely](#88-releasing-models-safely)
  - [Pinning model versions](#pinning-model-versions)
- [8.9 Monitoring](#89-monitoring)
- [8.10 Read and watch](#810-read-and-watch)
  - [Videos](#videos)
  - [MOOCs (full online courses)](#moocs-full-online-courses)
  - [Courses, repositories and interactive tools](#courses-repositories-and-interactive-tools)
  - [Practice questions online](#practice-questions-online)
- [8.11 Interview Q&A](#811-interview-qa)
  - [Choosing how to serve](#choosing-how-to-serve) (Q1–Q5)
  - [GPU memory and inference](#gpu-memory-and-inference) (Q6–Q12)
  - [Scaling](#scaling) (Q13–Q17)
  - [Releases](#releases) (Q18–Q21)
  - [Monitoring and cost](#monitoring-and-cost) (Q22–Q26)
  - [Energy and power](#energy-and-power) (Q27–Q28)
  - [Model pinning](#model-pinning) (Q29–Q31)
  - [Adapters and hardware](#adapters-and-hardware) (Q32–Q33)
- [8.12 Code](#812-code)
- [8.13 Build project](#813-build-project)
- [Teaching notes](#teaching-notes)

---

## 8.1 API or self-hosting

| Factor | Hosted API (Claude, other providers, or the same models through Amazon Bedrock or Google's Gemini Enterprise Agent Platform, formerly Vertex AI) | Self-hosted open model (vLLM, SGLang, TensorRT-LLM on your GPUs) |
| --- | --- | --- |
| Quality | Frontier models | Open models; often enough for narrow tasks, especially after fine-tuning |
| Cost shape | Per token; no cost when idle | Per GPU-hour; cost per request depends on utilization ([8.12.5](#8125-cost-per-1000-requests)) |
| Effort | An HTTP call | Serving engine, GPUs, autoscaling, upgrades, on-call |
| Latency | Provider's; network round trip | You control it: model size, hardware, batching, placement |
| Data control | Provider's retention terms; regional endpoints | Data stays in your environment |
| Customization | Prompts, caching, provider fine-tuning where offered | Full fine-tuning, LoRA adapters, custom decoding |
| Capacity | Rate limits and tiers | GPU availability and quotas |

A common pattern: use an API for the main product and for anything that needs frontier quality, and self-host a small fine-tuned model for one high-volume, narrow task (classification, extraction, routing) once its volume keeps GPUs busy, or when data must not leave your environment.

## 8.2 Serving stack

```mermaid
flowchart LR
    C[Clients] --> G[LLM gateway<br/>topic 6]
    G -->|frontier tasks| API[Hosted APIs]
    G -->|narrow high-volume tasks| LB[Load balancer]
    LB --> R1[Replica 1: vLLM<br/>model on 1-8 GPUs]
    LB --> R2[Replica 2]
    LB -.-> RN[Replica N]
    AS[Autoscaler] -->|queue depth, KV cache use| LB
    REG[(Model registry:<br/>weights, version, eval results)] --> R1
    REG --> R2
    R1 --> M[Metrics: TTFT, tokens/s,<br/>queue, KV cache, errors]
    R2 --> M
    M --> AS
    M --> D[Dashboards and alerts:<br/>SLOs, cost, drift]
```

## 8.3 Key concepts

| Concept | What it is | What interviewers check |
| --- | --- | --- |
| API vs self-hosting | Pay per token, or run open models on your GPUs | Utilization, quality, data control, team effort |
| GPU vs API cost | Per-token price against GPU-hours divided by requests served | Break-even volume; idle replicas cost money |
| Prefill and decode | Processing the prompt in one parallel pass, then generating one token per step | Prefill is compute-bound; decode is memory-bandwidth-bound |
| GPU memory | Weights + KV cache + activations and overhead | Estimating whether a model fits and how many requests run at once |
| KV cache | Stored keys and values of every past token, per layer, so decoding doesn't recompute them | Formula; grows with context length and concurrency |
| Grouped-query attention | Several query heads share one key/value head | 4× smaller KV cache for Llama 3.1 8B (8 KV heads instead of 32) |
| vLLM | Open-source serving engine with PagedAttention, continuous batching and an OpenAI-compatible API | What it does differently from plain `generate` |
| PagedAttention | KV cache stored in fixed-size blocks allocated on demand, like virtual memory pages | Removes fragmentation, so more requests fit |
| Continuous batching | Requests join and leave the batch at every decoding step | Higher throughput and lower waiting than static batching |
| Prefix caching | Reusing the KV cache of a shared prompt prefix across requests | Same idea as provider prompt caching |
| Quantization | Storing weights (and sometimes activations or the KV cache) in fewer bits | INT8, FP8, INT4; quality and speed trade-offs |
| INT8 and 4-bit quantization | LLM.int8, SmoothQuant (8-bit); GPTQ, AWQ (4-bit weights) | Why scales per group; outliers |
| Local models (GGUF) | llama.cpp's single-file format with weights and metadata, with many quantization types | Laptops, edge devices, Ollama |
| Speculative decoding | A draft model proposes tokens; the target verifies several in one pass | Same output; speedup depends on acceptance rate |
| Tensor and pipeline parallelism | Splitting one model across GPUs by layer slices or by layers | When the model doesn't fit on one GPU |
| Autoscaling | Adding and removing replicas with load | Which metric to scale on; minimum replicas |
| Cold starts | Time for a new replica to download weights, load them and start serving | Minutes for large models; warm pools |
| Serverless inference | Per-second or per-request GPU billing with scale to zero | Cold starts vs paying for idle GPUs |
| Model versioning | Every deployed model and prompt has an immutable version with its eval results | Rollback; reproducing an old answer |
| Model pinning | Calling a fixed snapshot ID, or for open weights a commit hash, instead of an alias the provider can move | Alias vs snapshot; retirement dates; what still changes |
| Shadow traffic | Sending copies of real requests to a new version without showing its output | Testing load and quality safely |
| Canary releases | Sending a small, growing share of traffic to the new version with automatic rollback | Stages, metrics, statistical checks |
| Latency SLOs | Targets such as p95 TTFT under 1 s for 99.9% of minutes | SLIs, error budgets |
| Monitoring | Latency, throughput, queue, KV cache use, errors, quality signals | Which metrics an LLM server exposes |
| Drift monitoring | Detecting changes in inputs or outputs relative to a reference period | PSI, embedding drift, eval scores over time |
| Multi-region and fallback providers | Serving from several regions or providers for availability and data residency | [Topic 6](06-ai-system-design.md#65-reliability-errors-retries-fallbacks) |
| Cost dashboards | Cost per request, per tenant, per feature; GPU utilization | Finding waste |

## 8.4 GPU memory and the formulas behind it

Memory for the weights, with P parameters stored at b bytes each (2 for FP16 or BF16, 1 for INT8 or FP8, 0.5 for INT4):

```math
M_{\text{weights}} = P \times b
```

KV cache per token, with L layers, H_kv key/value heads, head dimension d and b bytes per value. The factor 2 counts keys and values:

```math
M_{\text{KV per token}} = 2 \times L \times H_{kv} \times d \times b
```

Requests that fit at once, given GPU memory M, a usable fraction u, overhead O and context length T:

```math
N_{\text{concurrent}} = \left\lfloor \frac{u\,M - M_{\text{weights}} - O}{M_{\text{KV per token}} \times T} \right\rfloor
```

Why decoding is memory-bound: generating one token for a batch of B sequences reads every weight once (P × b bytes) and does about 2PB floating-point operations, so about B operations per byte read in BF16. An H100 SXM can do about 990 trillion dense BF16 operations per second (NVIDIA's spec sheet lists 1,979 with sparsity, twice the dense rate) against 3.35 TB/s of memory bandwidth, roughly 295 operations per byte, so until the batch reaches a few hundred sequences the compute units wait on memory and per-step time is set by bandwidth (reading the KV cache adds more bytes per step):

```math
t_{\text{step}} \gtrsim \frac{P \times b}{\text{memory bandwidth}}
```

For an 8B model in BF16 (16 GB) on that GPU, that is at least 4.8 ms per step, about 200 tokens per second for one sequence. Batching uses the same weight reads for many sequences, which is why throughput rises with batch size until compute or KV cache memory runs out. Quantizing the weights reduces the bytes read per step, which is why 4-bit weights speed up decoding at small batch sizes.

Results from [8.12.1](#8121-gpu-memory-calculator):

| Model | FP16 weights | INT4 weights | KV cache per token | Concurrent 4k-token requests |
| --- | --- | --- | --- | --- |
| Llama 3.1 8B | 16.1 GB | 4.0 GB | 128 KiB | 6 on 24 GB, 100 on 80 GB, 29 on 24 GB with INT4 weights |
| Llama 3.1 70B | 141 GB | 35 GB | 320 KiB | Doesn't fit on 80 GB in FP16; 25 with INT4 weights; 103 on four 80 GB GPUs |

## 8.5 Inference optimizations

| Technique | What it does | Gain | Cost |
| --- | --- | --- | --- |
| Continuous batching | Schedules at each decoding step: finished sequences leave, waiting ones join ([Orca](https://www.usenix.org/conference/osdi22/presentation/yu)) | Higher throughput and much less waiting than static batching ([8.12.2](#8122-batching-and-kv-cache-allocation)) | Scheduler complexity; built into every modern engine |
| PagedAttention | KV cache in fixed-size blocks allocated as sequences grow ([vLLM paper](https://arxiv.org/abs/2309.06180)) | Near-zero KV cache waste; 2–4× throughput over earlier systems in the paper | Custom attention kernels |
| Prefix caching | Keeps KV blocks of common prefixes (system prompts, documents) for reuse | Lower TTFT and less compute for repeated prefixes | Memory held by cached blocks |
| Chunked prefill | Splits long prompts into chunks interleaved with decode steps | Long prompts don't stall other requests' token generation | Slightly slower prefill |
| Weight quantization (INT8, FP8, INT4) | Fewer bits per weight ([GPTQ](https://arxiv.org/abs/2210.17323), [AWQ](https://arxiv.org/abs/2306.00978), [LLM.int8](https://arxiv.org/abs/2208.07339), [SmoothQuant](https://arxiv.org/abs/2211.10438)) | 2–4× less memory; faster memory-bound decoding | Some quality loss, larger at 4 bits; check with evals |
| KV cache quantization | Stores keys and values in FP8 | About 2× more tokens in the cache | Small quality loss |
| Speculative decoding | Draft model or extra heads propose tokens; the target verifies them in one pass ([Leviathan et al.](https://arxiv.org/abs/2211.17192), [Chen et al.](https://arxiv.org/abs/2302.01318), [Medusa](https://arxiv.org/abs/2401.10774)) | 2–3× in the papers at low batch sizes; same outputs | Extra compute; gains shrink at high batch sizes |
| Tensor parallelism | Splits each layer's matrices across GPUs in one server | Fits larger models; lower latency per token | Communication between GPUs every layer |
| Pipeline parallelism | Puts different layers on different GPUs or servers | Fits very large models across servers | Idle time between stages |
| Disaggregated prefill and decode | Runs prefill and decode on separate GPU pools ([NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo)) | Tune each phase separately | Moving KV caches between machines |

**Quantization in practice** ([8.12.3](#8123-quantization)): rounding opt-125m's weights to INT8 per row changed perplexity from 60.04 to 60.11. Rounding to INT4 with one scale per tensor broke the model (perplexity 5,152), because a few large weights set the scale and every other weight rounds to zero or near it. One scale per row gave 119, and one per group of 128 weights gave 75. That is why 4-bit formats (GPTQ, AWQ, GGUF's Q4_K) use small groups. Small models lose more from quantization than large ones, so check your own model with evals.

## 8.6 Serving engines and platforms

| Option | What it is | Use when |
| --- | --- | --- |
| [vLLM](https://github.com/vllm-project/vllm) | Open-source engine: PagedAttention, continuous batching, prefix caching, quantization formats, speculative decoding, OpenAI-compatible server | The default choice for self-hosting on GPUs |
| [SGLang](https://github.com/sgl-project/sglang) | Open-source engine with RadixAttention (prefix sharing as a tree) and a structured-generation language | Many shared prefixes, agents, structured outputs |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | NVIDIA's compiled engines for its GPUs | Lowest latency on NVIDIA hardware; more build steps |
| [Text Generation Inference](https://github.com/huggingface/text-generation-inference) | Hugging Face's server | Existing deployments only; the repository is now archived |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Ollama](https://github.com/ollama/ollama) | C/C++ inference with [GGUF](https://huggingface.co/docs/hub/gguf) files, CPU and Apple GPU support | Laptops, edge devices, local development |
| [KServe](https://kserve.github.io/website/), [Ray Serve](https://docs.ray.io/en/latest/serve/index.html) | Platforms that run engines on Kubernetes or Ray with scaling and routing | Many models, existing Kubernetes or Ray clusters |
| Managed endpoints (Bedrock, Gemini Enterprise Agent Platform, cloud GPU platforms) | The provider runs the servers; some offer open models and serverless GPUs | Self-hosted models without running the infrastructure |

**GGUF and local models.** GGUF stores tensors and metadata (tokenizer, architecture, quantization type) in one file. Quantization types are named by bits and method, such as Q4_K (4-bit weights in blocks of 32 with 6-bit scales, about 4.5 bits per weight) and Q8_0. A 7–8B model at Q4 needs about 5 GB and runs on a laptop at interactive speed, which is useful for development, offline use and data that can't leave the device.

**Managed model platforms, with AWS Bedrock as the example.** A cloud platform sells more than hosted models; the extra services are what an interviewer asks about. [Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/what-is-bedrock.html) gives one API (the [Converse API](https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html)) to models from several providers, including Anthropic's Claude, Meta's Llama, Mistral and Amazon Nova, billed through your AWS account. Around it:

| Service | What it does | The part of this guide it replaces |
| --- | --- | --- |
| [Knowledge Bases](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base.html) | Managed RAG: connects to your data, chunks and embeds it, stores the vectors, and answers through Retrieve and RetrieveAndGenerate APIs | The ingestion and retrieval pipeline in [topic 2](02-rag-and-retrieval-metrics.md) |
| [Guardrails](https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails.html) | Content filters (including prompt attacks), denied topics, word filters, filters that block or mask sensitive information such as PII, contextual grounding checks (is the answer supported by the source?) and Automated Reasoning checks against written rules, on inputs and outputs | Input and output checks in [topic 5](05-design-patterns.md#55-guardrails-and-defensive-ux) and [topic 7](07-ai-security.md) |
| [AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html) | Runs agents in production: a serverless runtime with session isolation, short- and long-term memory, a gateway that turns APIs and Lambda functions into MCP tools, identity, a code interpreter, a browser, and observability. It works with LangGraph, CrewAI and other frameworks, and with models outside Bedrock. Newer components add policies, evaluations and a registry | The agent loop, memory and MCP plumbing in [topic 3](03-ai-agents-memory-and-mcp.md) |

Google Cloud's Gemini Enterprise Agent Platform (formerly Vertex AI) and Microsoft's Azure AI Foundry offer the same kinds of services. The trade-off is the usual one for managed services: faster to start and inside your cloud's access controls and contracts, but less control over each stage (chunking, reranking, prompts) and a closer tie to one cloud.

## 8.7 Scaling: autoscaling, cold starts, regions

- **Scale on the right metric.** CPU use says little about an LLM server. Scale on queue length (`vllm:num_requests_waiting`), KV cache use (`vllm:kv_cache_usage_perc`), or TTFT against the SLO. Kubernetes' [Horizontal Pod Autoscaler](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/) with custom metrics or [KEDA](https://keda.sh/) can do this.
- **Cold starts.** A new replica needs a GPU node, the container image, the weights (16 GB for an 8B model in BF16; 140 GB for 70B), loading onto the GPU, and engine start-up (memory profiling, CUDA graph capture). Rough time: provisioning + weights ÷ download speed + load time. At 1 GB/s, the 70B weights alone take over two minutes. Reduce it with weights cached on local disk or in the image, faster storage, quantized weights, a pool of warm spare replicas, and scaling up before load arrives (by schedule or by forecasting).
- **Minimum replicas.** At least two in production so one failure or upgrade doesn't stop the service. That fixed cost is why low-volume self-hosting is expensive ([8.12.5](#8125-cost-per-1000-requests)).
- **Serverless GPUs** bill per second and can scale to zero, which suits spiky or low traffic if users can tolerate occasional cold starts.
- **Multi-region:** replicas in more than one region for availability and data residency, with the gateway routing by region and falling back across regions or to an API ([topic 6](06-ai-system-design.md#65-reliability-errors-retries-fallbacks)).
- **Load balancing:** route by current load (queue length) instead of round robin, and send requests with the same prefix to the same replica so prefix caching works.

### Electricity and power

Electricity matters at two scales: the energy one request uses, and the power a data centre can get from the grid. In 2026 the second is the tighter limit on how fast AI capacity grows.

| Figure | Source |
| --- | --- |
| Data centres worldwide used about 485 TWh in 2025, 17% more than in 2024; AI-focused data centres grew 50%. The IEA projects about 950 TWh in 2030, around 3% of the world's electricity, with AI-focused data centres tripling | [IEA: Key Questions on Energy and AI (2026)](https://www.iea.org/reports/key-questions-on-energy-and-ai/executive-summary) |
| US data centres used 176 TWh in 2023 (4.4% of US electricity), projected at 325–580 TWh (6.7–12%) by 2028 | [US DOE on the LBNL report (Dec 2024)](https://www.energy.gov/articles/doe-releases-new-report-evaluating-increase-electricity-demand-data-centers) |
| The median Gemini Apps text prompt used 0.24 Wh in May 2025, counting the whole stack: AI accelerators 0.14 Wh, host CPU and memory 0.06 Wh, idle reserve machines 0.02 Wh, data-centre overhead (cooling, power conversion) 0.02 Wh. Counting only active chips gives 0.10 Wh. Energy per median prompt fell 33× in one year | [Google paper](https://arxiv.org/abs/2508.15734) and [blog post](https://cloud.google.com/blog/products/infrastructure/measuring-the-environmental-impact-of-ai-inference) |
| A typical GPT-4o query is estimated at about 0.3 Wh, a tenth of the 3 Wh figure often quoted from 2023 | [Epoch AI (Feb 2025)](https://epoch.ai/gradient-updates/how-much-energy-does-chatgpt-use) |
| Across 46 models on H100 and B200 GPUs: the task type changed energy per response by up to 25×, and a reasoning answer on Qwen 3 32B used 23× the energy of a chat answer ([8.12.9](#8129-energy-per-request-and-a-sites-power-budget)), because answers are longer and long sequences allow smaller batches; video generation can use over 100× the energy of an image; GPU utilization alone changes energy 3–5× | [ML.ENERGY: Where Do the Joules Go? (Jan 2026)](https://arxiv.org/abs/2601.22076), [leaderboard](https://ml.energy/leaderboard) |
| Energy per AI task is falling by at least 10× a year, but reasoning, agent and video requests can use hundreds or thousands of times the energy of a simple text query. Grid connections, gas turbines, transformers and memory chips are in short supply; slow grid connections are pushing US developers to build gas generation on site | [IEA: Key Questions on Energy and AI (2026)](https://www.iea.org/reports/key-questions-on-energy-and-ai/executive-summary) |

What this means when you build or run an LLM service:
- **State the measurement boundary.** Per-request figures differ by 10× partly because of what they count. Google's full-stack figure is 1.72× its accelerator energy; a chips-only estimate at theoretical utilization is lower still.
- **Energy per request ≈ input tokens × prefill energy per token + output tokens × decode energy per token.** Decode usually dominates for chat, because each output token is a separate step that reads all the weights, while prefill processes the whole prompt in parallel. Long prompts (RAG context, long documents) and agents that resend a growing context on every call make the prefill term large; prefix caching removes most of it for repeated context. Published per-token figures such as ML.ENERGY's divide the whole response's energy, prefill included, by its output tokens, so they hold only for prompts of similar length. Energy per token falls as the batch grows, until the GPU is fully used. So the levers are the ones that cut cost: batch to the latency limit, use a smaller or quantized model when it passes evals, keep outputs short, cache prefixes and answers, and send easy requests to models without reasoning.
- **Electricity is a small share of cost; power is the limit on capacity.** At industrial prices, the electricity for a fully loaded GPU-hour (including host, idle reserve and cooling) is about 3% of the rental price ([8.12.9](#8129-energy-per-request-and-a-sites-power-budget)). What a provider can't easily buy is more megawatts: a site's grid connection fixes how many GPUs it can run. When power is fixed, throughput per watt (tokens per second per watt, which is tokens per joule) decides how many users the site can serve.
- **Reasoning and agents change the arithmetic.** In 8.12.9, a 100 MW site that can serve about 32 billion chat answers a day serves about 1.4 billion reasoning answers. Cap reasoning effort and agent steps per request, and turn reasoning off where evals show it doesn't help.

## 8.8 Releasing models safely

A "model release" includes any change that alters outputs: new weights, a new provider model version, a prompt change, new retrieval settings, a new quantization.

1. **Version everything.** Weights (by hash), prompt, tokenizer, engine version and settings, each with its offline eval results, in a registry. Production requests log the versions that served them.
2. **Offline evals** must pass the CI gate ([topic 4](04-evals.md)).
3. **Shadow traffic.** Send a copy of real requests to the new version, discard its outputs for users, and compare: latency and errors under real load, agreement with the current version, judge scores on samples. Nothing reaches users. Don't shadow requests that trigger side effects (tool calls that write).
4. **Canary.** Route 1%, then 5%, 25%, 50% of traffic to the new version, comparing error rate, latency, guardrail blocks and quality signals with the current version at each stage. Roll back automatically when the canary is significantly worse ([8.12.6](#8126-canary-releases-and-drift)). Google's SRE workbook covers [canarying releases](https://sre.google/workbook/canarying-releases/).
5. **Promote** when the canary has enough data to show it isn't worse by more than an agreed margin. Keep the old version deployable for fast rollback.
6. **A/B tests** answer a different question (is the new version better for users?) and need longer runs and product metrics.

For hosted APIs, pin a snapshot ID and treat a provider's model upgrade as a release: run evals, then shadow and canary through the gateway.

### Pinning model versions

A model is pinned when its behaviour changes only when you deploy a change. Without a pin, the provider can move your application to a different model, and the offline evals, canary and rollback plan above describe a model that is no longer the one serving users.

**Snapshots and aliases.** A snapshot ID always refers to the same model. An alias is a name the provider points at a snapshot and can move.

| Where | Fixed snapshot | Alias that can move | Notice |
| --- | --- | --- | --- |
| Claude API | Every ID from the 4.6 generation on, such as `claude-sonnet-4-6` or `claude-opus-5-5`, though they carry no date; dated IDs before that, such as `claude-haiku-4-5-20251001` | For models before 4.6 only, the undated name, such as `claude-haiku-4-5`, which points to the latest snapshot of that version | At least 60 days before a public model retires; afterwards requests return 404 `not_found_error` ([deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations)) |
| OpenAI API | Dated snapshots for older models, such as `gpt-4.1-mini-2025-04-14`; the models page lists the current GPT-6 models (such as `gpt-6.2-sol`) only under undated IDs | For models with dated snapshots, the undated name, which points to a default snapshot | Listed on the [deprecations page](https://developers.openai.com/api/docs/deprecations) |
| Gemini API | Stable versions ("usually don't change") | `-latest` names such as `gemini-flash-latest`, "hot-swapped with every new release" | 2 weeks by email before the model behind `-latest` changes; preview models at least 2 weeks before deprecation ([models](https://aistudio.google.com/docs/models)) |
| Amazon Bedrock and Google Cloud | The provider's model ID, called on Bedrock through an inference profile such as `global.anthropic.claude-opus-5-5` | | Partner platforms set their own retirement dates, which can differ from the model maker's |
| Hugging Face Hub | `revision=` a full 40-character commit hash | The default `main`, any branch, or a tag: the repository owner can push to them at any time | None |

Anthropic's docs call it a common misconception that dateless IDs such as `claude-sonnet-4-6` are aliases: from the 4.6 generation on, the dateless ID is the snapshot, and an updated model ships under a new ID ([model IDs and versioning](https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions)). Aliases are fine for prototypes and for trying a new model; production traffic should name a snapshot.

**What else to pin.** Anything in the release list above that changes outputs:
- **The API version.** Claude API requests carry an `anthropic-version` header. Version `2026-10-21` removed `temperature`, `top_p` and `top_k`, so a request that sends them gets a 400 error ([API versions](https://platform.claude.com/docs/en/api/versioning)). The SDK sets the header, so upgrading the SDK can move you to a new API version: pin the SDK in your lockfile and read its changelog before upgrading.
- **Prompts, tool definitions, output schemas and sampling settings**, versioned with the code and linked to eval results ([topic 4](04-evals.md#47-interview-qa), Q22).
- **For self-hosted models:** the weights by commit hash and file hash, the tokenizer, the serving engine's version and settings (precision, quantization, batching), and the GPU type. In [8.12.10](#81210-pinning-model-versions), the same pinned GPT-2 weights run in bfloat16 instead of float32 gave a different greedy output on all 5 test prompts, one of them from the first token.

**What a pin doesn't cover.**
- **The serving infrastructure.** For a given Claude model ID the weights are fixed, but the request router, safety classifiers and sampling code around the model can change and occasionally cause small differences in behaviour. In August and September 2025, three infrastructure bugs lowered the quality of some Claude responses with no change of model ID: requests routed to servers configured for a different context window (16% of Sonnet 4 requests in the worst hour), corrupted output on some servers, and a compiler bug in approximate top-k sampling on TPUs ([Anthropic postmortem, Sep 2025](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues)). Your own evals on live traffic are what detect this ([8.9](#89-monitoring)).
- **Nondeterminism.** The same request can give different outputs even at temperature 0 ([topic 1](01-llm-basics.md#15-interview-qa), Q8), so compare score distributions, not single outputs.
- **Retirement.** A pin lasts only until the model retires. After that, requests fail and there is nothing to roll back to.

Why this matters: Chen et al. measured the March and June 2023 versions of GPT-4 on the same questions, and accuracy at identifying prime numbers fell from 84% to 51% ([How is ChatGPT's behavior changing over time?](https://arxiv.org/abs/2307.09009)). An application on an alias can get changes like this without deploying anything.

**Upgrade checklist.**
1. Check every configured model ID against the providers' deprecation pages on a schedule, and alert well before the retirement date, including the earliest possible dates ("not sooner than") for models that have no announced retirement yet ([8.12.10](#81210-pinning-model-versions)).
2. Log the model ID each response reports (the response's `model` field) with every request, so a change in quality can be matched to a change of model.
3. Treat the new ID as a release: read the provider's migration guide for changed parameters and behaviour, run the offline evals, then shadow and canary as above.
4. Keep the old ID configured until the canary passes, and start early enough that the switch is finished well before the retirement date.
5. For self-hosted models, record a hash of the weights and golden outputs for fixed prompts, and check both when a server starts.

## 8.9 Monitoring

| Layer | Metrics | Example alert |
| --- | --- | --- |
| User-facing SLOs | TTFT p95, end-to-end latency p95, error rate, availability | p95 TTFT above 1 s for 10 minutes |
| Serving engine (vLLM names) | `time_to_first_token_seconds`, `inter_token_latency_seconds`, `e2e_request_latency_seconds`, `num_requests_running`, `num_requests_waiting`, `kv_cache_usage_perc`, `num_preemptions`, `prefix_cache_hits` | Requests waiting > 0 for 5 minutes; KV cache above 95% |
| GPU | Utilization, memory, temperature, errors | GPU errors; utilization below 20% for a day (wasted money) |
| Quality | Online judge scores, guardrail blocks, refusals, thumbs down, task success ([topic 5](05-design-patterns.md#57-llm-observability)) | Judge pass rate drops 3 points from the 7-day average |
| Drift | Input length, topic mix, language, embedding distribution, output length | PSI above 0.25 on topic mix |
| Cost | Cost per request, per tenant and feature; GPU-hours per 1,000 requests | Cost per request up 30% week over week |

**Latency SLOs.** An SLI is the measured quantity (the share of requests with TTFT under 1 s); the SLO is the target (99% over 28 days); the error budget is the allowed shortfall (1% of requests), and spending it fast triggers alerts and a freeze on risky releases ([Google SRE book](https://sre.google/sre-book/service-level-objectives/)). For LLMs, set separate SLOs for TTFT and for time per output token, and per product surface, since a chat UI and a batch job have different needs.

**Drift.** Inputs change: new products, new user groups, seasonal topics, longer documents. Compare this week with a reference period using the population stability index (rule of thumb: below 0.1 stable, 0.1–0.25 moderate, above 0.25 large) on numeric features and categories, or distances between embedding distributions. Drift is a reason to look, not proof of a problem: follow it with eval scores on recent samples.

## 8.10 Read and watch

| Source | What you get from it |
| --- | --- |
| [vLLM paper: PagedAttention](https://arxiv.org/abs/2309.06180) and [vLLM blog post](https://vllm.ai/blog/2023-06-20-vllm) | Why KV cache memory limits batching and how paging fixes it |
| [Orca (OSDI 2022)](https://www.usenix.org/conference/osdi22/presentation/yu) and [Anyscale: Continuous batching](https://www.anyscale.com/blog/continuous-batching-llm-inference) | Iteration-level scheduling; static vs continuous batching explained with diagrams |
| [NVIDIA: Mastering LLM techniques: inference optimization](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/) | KV cache, batching, parallelism and quantization in one article |
| [Databricks: LLM inference performance engineering](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices) | Memory bandwidth, TTFT, time per output token, hardware comparisons |
| [Speculative decoding (Leviathan et al.)](https://arxiv.org/abs/2211.17192), [speculative sampling (Chen et al.)](https://arxiv.org/abs/2302.01318), [Medusa](https://arxiv.org/abs/2401.10774), [Hugging Face: Assisted generation](https://huggingface.co/blog/assisted-generation) | How draft-and-verify works, with measured speedups |
| [LLM.int8](https://arxiv.org/abs/2208.07339), [SmoothQuant](https://arxiv.org/abs/2211.10438), [GPTQ](https://arxiv.org/abs/2210.17323), [AWQ](https://arxiv.org/abs/2306.00978), [Transformers quantization overview](https://huggingface.co/docs/transformers/main/en/quantization/overview) | The main quantization methods and when to use each |
| [GGUF on the Hugging Face Hub](https://huggingface.co/docs/hub/gguf), [llama.cpp](https://github.com/ggml-org/llama.cpp), [Ollama](https://github.com/ollama/ollama) | Local inference and quantization types |
| [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang), [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM), [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) | Serving engines |
| [KServe](https://kserve.github.io/website/), [Ray Serve](https://docs.ray.io/en/latest/serve/index.html), [Kubernetes HPA](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/), [KEDA](https://keda.sh/) | Running and scaling model servers |
| [Google SRE workbook: Canarying releases](https://sre.google/workbook/canarying-releases/) and [SRE book: SLOs](https://sre.google/sre-book/service-level-objectives/) | Canary design; SLIs, SLOs and error budgets |
| [safetensors](https://github.com/safetensors/safetensors) | Safe, fast weight format (no code execution on load) |
| [Anthropic: Model IDs and versioning](https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions), [model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations), [API versions](https://platform.claude.com/docs/en/api/versioning); [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations); [Gemini model versions](https://aistudio.google.com/docs/models); [Hugging Face: download a pinned revision](https://huggingface.co/docs/huggingface_hub/guides/download) | Snapshots, aliases, retirement notice and API versions for each provider ([8.8](#pinning-model-versions)) |
| [Anthropic: A postmortem of three recent issues](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues) and [How is ChatGPT's behavior changing over time?](https://arxiv.org/abs/2307.09009) | Quality changes with the same model ID, and differences between versions of one model |
| [IEA: Key Questions on Energy and AI (2026)](https://www.iea.org/reports/key-questions-on-energy-and-ai/executive-summary), [Google: Measuring the environmental impact of delivering AI at Google scale](https://arxiv.org/abs/2508.15734), [ML.ENERGY: Where Do the Joules Go?](https://arxiv.org/abs/2601.22076) and [leaderboard](https://ml.energy/leaderboard), [Epoch AI: How much energy does ChatGPT use?](https://epoch.ai/gradient-updates/how-much-energy-does-chatgpt-use) | Data-centre electricity demand, energy per request and how to measure it ([8.7](#electricity-and-power)) |
| [Amazon Bedrock overview](https://docs.aws.amazon.com/bedrock/latest/userguide/what-is-bedrock.html), [Knowledge Bases](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base.html), [Guardrails](https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails.html), [AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html) | A managed platform's model access, RAG, guardrails and agent services ([8.6](#86-serving-engines-and-platforms)) |

Everything below is free to use. Lengths and upload dates come from YouTube; repositories were checked on GitHub (stars, last update, not archived) on 20 Dec 2026.

### Videos

| Video | Length | What it covers |
| --- | --- | --- |
| [IBM Technology: What is vLLM?](https://www.youtube.com/watch?v=McLdlg5Gc9s) (2025) | 5 min | How vLLM reduces memory fragmentation and latency when serving LLMs. Watch this first. |
| [KodeKloud: Understanding vLLM with a hands-on demo](https://www.youtube.com/watch?v=qdPkA5mxLhg) (2026) | 15 min | Serving a model with vLLM and why it handles throughput, concurrency and the KV cache well ([8.12.8](#8128-serving-an-open-model-with-vllm)) |
| [IBM Technology: Faster LLMs with speculative decoding](https://www.youtube.com/watch?v=VkWlLSTdHs8) (2025) | 10 min | A draft model proposes tokens and the large model verifies them, for 2–4x faster generation with the same output |
| [Efficient NLP: Speculative decoding, when two LLMs are faster than one](https://www.youtube.com/watch?v=S-8yr_RibJ4) (2023) | 13 min | How a small draft model and a large target model work together, in more detail ([8.12.4](#8124-speculative-decoding)) |
| [Umar Jamil: Quantization explained with PyTorch](https://www.youtube.com/watch?v=0VdNflU08yA) (2023) | 51 min | Integer and floating-point formats, symmetric and asymmetric quantization, ranges, post-training quantization and quantization-aware training, in code ([8.12.3](#8123-quantization)) |
| [Maarten Grootendorst: GPTQ vs GGUF vs AWQ](https://www.youtube.com/watch?v=mNE_d-C82lI) (2023) | 16 min | Loading pre-quantized models in each of the three formats and when to use which |

Topic 6 lists more serving videos: KV cache and paged attention, continuous batching, Mark Moyou on sizing a deployment, and the Stanford CS336 inference lecture ([6.8](06-ai-system-design.md#68-read-and-watch)).

### MOOCs (full online courses)

Full courses with a syllabus and a sequence of lectures, from universities and course platforms. The lectures and materials are free unless the row says otherwise. Checked on 20 Dec 2026.

| Course | Format and cost | What it covers |
| --- | --- | --- |
| [MIT 6.5940: TinyML and Efficient Deep Learning Computing, Fall 2024](https://hanlab.mit.edu/courses/2024-fall-65940) | Free: a video and slides for every lecture on the course page, and labs. Taught by Song Han. The course wasn't offered in 2025; a [Fall 2026 offering](https://hanlab.mit.edu/courses/2026-fall-65940), renamed TinyML and Efficient AI Computing, is also online | Quantization (two lectures), pruning, distillation, "Efficient LLM Deployment", long-context LLMs and distributed training ([8.4](#84-gpu-memory-and-the-formulas-behind-it)) |
| [DataTalksClub: MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp) | Free and self-paced; no live cohort is planned for 2026 | Experiment tracking, orchestration, model deployment (batch, web service, streaming), monitoring and best practices. Built for classical ML; the deployment and monitoring modules apply to LLM services too |
| [The Full Stack: Deep Learning Course, 2022](https://fullstackdeeplearning.com/course/2022/) | Free lecture videos, notes and labs | Use lecture 5 (deployment), lab 7 (web deployment), lecture 6 (continual learning) and lab 8 (model monitoring) |
| [CMU 11-868: Large Language Model Systems, Spring 2026](https://llmsystem.github.io/llmsystem2026spring/) | Free slides and homework on the course site; it is taught in person and the site links no lecture videos | Serving internals: batching, the KV cache, vLLM and SGLang, and quantization |
| [Made With ML](https://madewithml.com/) (Goku Mohandas, Anyscale) | Free lessons with code | Serving, jobs and services, CI/CD workflows and monitoring for one ML application |

### Courses, repositories and interactive tools

| Resource | What you get from it |
| --- | --- |
| [DeepLearning.AI: Quantization Fundamentals with Hugging Face](https://www.deeplearning.ai/short-courses/quantization-fundamentals-with-hugging-face/) and [Quantization in Depth](https://www.deeplearning.ai/short-courses/quantization-in-depth/) | Short course, free to enrol (the certificate needs a paid plan): linear quantization with Transformers and Quanto, then building the methods yourself |
| [DeepLearning.AI: Efficiently Serving LLMs](https://www.deeplearning.ai/short-courses/efficiently-serving-llms/) | Short course, free to enrol (the certificate needs a paid plan): KV caching, batching and serving many LoRA adapters from one server |
| [kipply: Transformer inference arithmetic](https://kipp.ly/transformer-inference-arithmetic/) | The memory and FLOP arithmetic behind [8.4](#84-gpu-memory-and-the-formulas-behind-it) |
| [vllm-project/production-stack](https://github.com/vllm-project/production-stack) | vLLM's reference deployment on Kubernetes: router, autoscaling, observability ([8.7](#87-scaling-autoscaling-cold-starts-regions)) |
| [Lilian Weng: Large transformer model inference optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/) | A survey of distillation, quantization, pruning, sparsity and architecture changes for faster inference |
| [stas00/ml-engineering](https://github.com/stas00/ml-engineering) | An open book on GPUs, networking, storage and inference for large models |

### Practice questions online

Answer each question out loud before reading the answer, then compare it with [8.11](#811-interview-qa).

| Source | Questions for this topic | Answers |
| --- | --- | --- |
| [AI Engineer Interview Questions: inference and production](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/08-inference-and-production) | A crash course followed by 62 questions on serving, quantization, batching, latency and cost | In the repository |
| [AI Engineer Interview Questions: coding challenges](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/12-coding-challenges) | Implement it yourself in NumPy, then run the tests: KV cache, speculative decoding, beam search | A reference solution and tests in each file |
| [AI Engineering Interview Questions (Amit Shekhar): LLMOps and production AI](https://github.com/amitshekhariitbhu/ai-engineering-interview-questions#llmops-and-production-ai) and [AI infrastructure and scalability](https://github.com/amitshekhariitbhu/ai-engineering-interview-questions#ai-infrastructure-and-scalability) | 53 and 39 questions | 33 of the 53 and 27 of the 39 link to an answer on the author's blog or YouTube channel; the rest have no answer |
| [LLMInterviewQuestions: deployment of LLMs](https://github.com/llmgenai/LLMInterviewQuestions#deployment-of-llm) | Question list collected from interviews | Questions only; the answers are in a paid course |

## 8.11 Interview Q&A

Answer each question out loud before opening it.

### Choosing how to serve

<details>
<summary><b>Q1. When would you self-host an open model instead of using an API?</b></summary>

When one or more of these holds: data must stay in your environment; volume on a narrow task is high and steady enough to keep GPUs busy; a fine-tuned small model meets the quality bar; you need latency or customization an API can't give (custom decoding, many LoRA adapters); or you need independence from a provider's capacity and pricing. Stay with an API when you need frontier quality, traffic is low or spiky, or the team can't run GPU infrastructure. Count the people cost too: on-call, upgrades and capacity planning. Many systems use both, routed by a gateway.

</details>

<details>
<summary><b>Q2. Compare the cost of self-hosting with an API for a given workload.</b></summary>

API cost per request = tokens × prices. Self-hosted cost per request = GPU cost per hour ÷ requests served per hour, and requests served depends on throughput at your latency target times utilization. In [8.12.5](#8125-cost-per-1000-requests), with 1,500 input and 300 output tokens, Claude Haiku 5.5 costs $0.30 per 1,000 requests. An assumed $4.50-per-hour GPU serving an 8B model at 10 requests a second costs $0.14 per 1,000 at 90% utilization, but $1.25 at 10%. Two always-on replicas cost $216 a day, equal to Haiku at 720,000 requests a day. Below that volume the API is cheaper, before counting engineering time; against Sonnet 5.5 the break-even is 36,000 requests a day, but then the comparison is also a quality question. Measure your real throughput before deciding.

</details>

<details>
<summary><b>Q3. What does a serving engine like vLLM do that `model.generate()` doesn't?</b></summary>

It serves many requests at once efficiently. Continuous batching schedules at each decoding step, so new requests start without waiting for a batch to finish. PagedAttention allocates the KV cache in blocks as sequences grow, instead of reserving the maximum length, so several times more requests fit in memory. It adds prefix caching, chunked prefill, quantized kernels, speculative decoding, tensor parallelism across GPUs, streaming, an OpenAI-compatible HTTP API and Prometheus metrics. A plain `generate` loop handles one batch at a time and wastes most of the GPU on real traffic.

</details>

<details>
<summary><b>Q4. When do local models with GGUF and llama.cpp make sense?</b></summary>

For development without a GPU server, for offline or on-device use (laptops, phones, edge boxes), and when data can't leave the device. GGUF packs weights, tokenizer and metadata in one file with quantization types such as Q4_K (about 4.5 bits per weight) and Q8_0, so a 7–8B model fits in about 5 GB and runs at interactive speed on a laptop with llama.cpp or Ollama. They aren't designed for high-concurrency serving; use vLLM or SGLang on GPUs for that.

</details>

<details>
<summary><b>Q5. When would you use a managed platform such as AWS Bedrock instead of calling a model provider's API directly, or instead of self-hosting?</b></summary>

Use **Bedrock (or Google's Gemini Enterprise Agent Platform, formerly Vertex AI)** when the company already runs on that cloud: requests stay inside its network and region, access goes through existing IAM roles, usage is on the same bill and committed spend, and security review is shorter because the cloud provider is already approved. You also get several model families behind one API, so switching or adding a fallback model is a configuration change, plus managed services for RAG (Knowledge Bases), guardrails and agents (AgentCore) when the team doesn't want to build them. Call the **provider's API directly** when you need the newest models and features first (they can arrive on the provider's own API before the cloud platforms), or provider-specific features, and the data-handling terms are acceptable. **Self-host** when the reasons in Q1 apply: data can't leave your environment, volume is high and steady, or a small fine-tuned model is enough. The managed RAG and agent services save weeks at the start, but check that you can still tune chunking, reranking and prompts, and run your own evals on them ([topic 4](04-evals.md)); move to your own pipeline when evals show the defaults are the limit.

</details>

### GPU memory and inference

<details>
<summary><b>Q6. How much GPU memory does it take to serve Llama 3.1 8B?</b></summary>

Weights: 8B parameters × 2 bytes = 16 GB in BF16, 8 GB in INT8, 4 GB in INT4. KV cache: 2 × 32 layers × 8 KV heads × 128 dimensions × 2 bytes = 128 KiB per token, so a 4k-token request needs 0.5 GB and an 8k one about 1 GB. Add a couple of GB for activations and runtime. On a 24 GB GPU in BF16 that leaves room for about 6 concurrent 4k-token requests; on an 80 GB GPU about 100; with INT4 weights on 24 GB about 29 ([8.12.1](#8121-gpu-memory-calculator)). The KV cache, not the weights, usually limits concurrency.

</details>

<details>
<summary><b>Q7. What is the KV cache, and why does it matter for serving?</b></summary>

During decoding, each new token attends to all previous tokens. Instead of recomputing their keys and values at every step, the server stores them: that store is the KV cache. It grows linearly with context length and with the number of concurrent requests, and it often uses more memory than the weights at high concurrency. So it determines how many requests fit on a GPU, which determines throughput and cost. Ways to shrink it: grouped-query attention in the model (4× smaller for Llama 3.1 8B), FP8 KV cache, paged allocation to avoid waste, shorter contexts, and prefix sharing.

</details>

<details>
<summary><b>Q8. Explain PagedAttention.</b></summary>

Earlier servers reserved a contiguous KV cache region per request for its maximum possible length, so most of it sat empty (fragmentation). PagedAttention splits the KV cache into fixed-size blocks and gives each request a block table mapping its logical positions to physical blocks, like virtual memory pages; blocks are allocated as the sequence grows and freed when it ends, and requests can share blocks for a common prefix. The vLLM paper reports near-zero waste and 2–4× higher throughput than earlier systems. In [8.12.2](#8122-batching-and-kv-cache-allocation), reserving the maximum length used 26% of reserved memory for tokens and fit 100 requests; paged allocation used 97–99% and fit 379–387.

</details>

<details>
<summary><b>Q9. Static vs continuous batching: what's the difference?</b></summary>

Static batching groups requests, runs them together until the longest one finishes, then starts the next batch: short requests wait for long ones, finished slots sit empty, and new requests wait for the whole batch. Continuous (iteration-level) batching checks at every decoding step: finished sequences leave and waiting ones join. In the [8.12.2](#8122-batching-and-kv-cache-allocation) simulation at 3 requests a second, static batching could only serve about 1.7 requests a second, so its queue grew and median time to first token reached 195 s; continuous batching kept it at 0.03 s and delivered 601 tokens a second against 364.

</details>

<details>
<summary><b>Q10. How does quantization affect quality and speed?</b></summary>

Quality: 8-bit weights usually lose little; 4-bit weights lose more, and the loss depends on the method and model size. Scales per small group of weights matter: in [8.12.3](#8123-quantization), INT4 with one scale per tensor broke opt-125m (perplexity 60.04 to 5,152), while groups of 128 gave 75. GPTQ and AWQ also use calibration data to choose roundings that protect important weights. Speed: decoding is memory-bound, so fewer bytes per weight speeds it up at small batch sizes, given kernels written for the format; without such kernels there may be no gain. The dynamic INT8 model in 8.12.3 was no faster on a laptop CPU, and only 43% smaller because its embedding stayed in FP32. Always check quality with your own evals after quantizing.

</details>

<details>
<summary><b>Q11. How does speculative decoding work, and when does it help?</b></summary>

A small draft model (or extra prediction heads, as in Medusa or EAGLE) proposes k tokens. The target model scores all k positions in one forward pass, which costs about the same as generating one token because decoding is memory-bound. Proposals are kept up to the first mismatch, plus the target's own token at that position. With greedy decoding the output is identical to the target's; with sampling, a rejection rule keeps the target's distribution. In [8.12.4](#8124-speculative-decoding), DialoGPT-small drafting for DialoGPT-large produced 2.8 tokens per target pass at k = 4, identical outputs on all six prompts, and about 1.3× faster generation on CPU. It helps most at low batch sizes and when draft and target agree often; at high batch sizes the GPU is already busy, and the gain shrinks.

</details>

<details>
<summary><b>Q12. A 70B model doesn't fit on one GPU. What are the options?</b></summary>

Quantize the weights (INT4 brings 141 GB down to about 35 GB, which fits on one 80 GB GPU with room for 25 concurrent 4k-token requests); use tensor parallelism to split each layer across 2–8 GPUs in one server (in [8.12.1](#8121-gpu-memory-calculator), two 80 GB GPUs in BF16 leave no room for the KV cache, four leave room for 103 requests); use pipeline parallelism across servers for even larger models; or use a smaller model, possibly fine-tuned or distilled, if evals allow. Tensor parallelism needs fast links between GPUs (NVLink), since GPUs exchange data at every layer.

</details>

### Scaling

<details>
<summary><b>Q13. How would you autoscale an LLM serving cluster?</b></summary>

Scale on metrics that reflect LLM load: requests waiting in the queue, KV cache use, or TTFT against the SLO, not CPU. Keep a minimum of two replicas, scale up quickly and down slowly to avoid oscillation, and account for cold starts by keeping warm spares or scaling ahead of predictable peaks. Route by queue length rather than round robin. Set a maximum based on GPU quota and budget, and shed or queue low-priority traffic when at the maximum.

</details>

<details>
<summary><b>Q14. What causes cold starts for model servers, and how do you reduce them?</b></summary>

A new replica must get a GPU node, pull the container image, download the weights (16 GB for an 8B model, 140 GB for 70B in BF16), load them into GPU memory, and start the engine (memory profiling, CUDA graph capture). That can take minutes for large models. Reduce it with weights on local NVMe or baked into the image, fast storage close to the GPUs, smaller or quantized weights, warm spare replicas, scheduled or predictive scale-up, and engine options that skip slow start-up steps when acceptable.

</details>

<details>
<summary><b>Q15. When does serverless GPU inference make sense?</b></summary>

When traffic is low, spiky or unpredictable, so always-on GPUs would sit idle: internal tools, prototypes, batch jobs, nightly runs. You pay per second of use and can scale to zero. The costs are cold starts when scaling from zero (seconds to minutes), a higher per-second price than reserved GPUs, and less control over hardware. For steady high traffic, reserved or always-on GPUs are cheaper.

</details>

<details>
<summary><b>Q16. How do you serve an LLM from multiple regions?</b></summary>

Run replicas in each region, put a gateway or global load balancer in front that routes users to the nearest healthy region, and keep model versions identical across regions through the same registry and release process. Keep data in its region where residency rules apply (prompts, logs, caches, vector stores). Plan capacity so the remaining regions can absorb a failed region's traffic, or fall back to a hosted API ([topic 6](06-ai-system-design.md#65-reliability-errors-retries-fallbacks)). GPU availability differs by region, which affects where you can grow.

</details>

<details>
<summary><b>Q17. Throughput or latency: how do you tune a self-hosted server?</b></summary>

Decide the latency target first (for example p95 TTFT under 1 s and at least 30 tokens per second per user), then maximize throughput within it. Larger batches and more concurrency raise throughput and cost efficiency but slow each request; limit the maximum number of concurrent sequences to keep within the SLO. Other levers: chunked prefill so long prompts don't stall decoding, prefix caching, quantization, speculative decoding at low load, tensor parallelism for lower per-token latency, and separate replicas (or disaggregated prefill and decode) for latency-sensitive and batch traffic. Measure with a load test at realistic prompt and output lengths.

</details>

### Releases

<details>
<summary><b>Q18. How do you version models in production?</b></summary>

Treat the deployable unit as weights + tokenizer + prompt + engine version and settings + retrieval configuration, and give each combination an immutable version in a registry, with its training data reference and eval results. Deploy by version, log the version on every request, and keep previous versions deployable for rollback. For hosted APIs, pin a snapshot ID instead of an alias (see [Pinning model versions](#pinning-model-versions)) and record which model served each request.

</details>

<details>
<summary><b>Q19. What is shadow traffic, and what does it catch?</b></summary>

Copies of real production requests sent to the new version, whose outputs are recorded but not shown to users. It catches problems offline evals miss: latency and memory under real load and real prompt lengths, crashes on unusual inputs, and differences in behaviour on real traffic (measured by agreement with the current version or by judges on samples). Don't shadow requests whose tool calls have side effects, or route those tools to stubs. Shadowing doubles the inference cost for the traffic copied, so sample it.

</details>

<details>
<summary><b>Q20. Design a canary release for a new model version.</b></summary>

Route a small share of traffic (1%) to the new version, then 5%, 25% and 50%, holding each stage long enough to collect data. At each stage compare the canary with the current version on error rate, latency, guardrail blocks and quality signals (judge pass rate, thumbs down, task success), and roll back automatically if the canary is significantly worse. Promote only when the data shows it isn't worse by more than an agreed margin. In [8.12.6](#8126-canary-releases-and-drift), a release that was 4 points worse was rolled back at 1% in all 500 simulations after 1,000 canary requests; one 1 point worse was usually stopped at 1% or 5%; a release of equal quality was promoted 491 times out of 500. Use sticky assignment so a user sees one version.

</details>

<details>
<summary><b>Q21. A new model version is live and complaints rise. What do you do?</b></summary>

Roll back first if the evidence points to the release (complaints started with the rollout, canary metrics are worse), since rollback is fast if the old version stayed deployable. Then investigate with traces: which requests, which version served them, what changed in outputs. Turn the failures into eval cases, fix, and re-release through shadow and canary. Afterwards, ask why the gates missed it: a missing eval case, a canary metric that didn't capture the problem, or a stage that was too short.

</details>

### Monitoring and cost

<details>
<summary><b>Q22. What would you monitor for a self-hosted LLM service?</b></summary>

User-facing SLOs (TTFT, time per output token, end-to-end latency, errors), engine metrics (requests running and waiting, KV cache use, preemptions, prefix cache hits, tokens per second; vLLM exposes these with Prometheus names such as `vllm:num_requests_waiting` and `vllm:kv_cache_usage_perc`), GPU health and utilization, quality signals (judge scores, guardrail blocks, feedback), input and output drift, and cost per request, per tenant and per GPU-hour. Alert on SLO burn rate and sustained queueing, not on single spikes.

</details>

<details>
<summary><b>Q23. How do you define latency SLOs for an LLM product?</b></summary>

Choose SLIs that match what users notice: TTFT for chat, time per output token for long answers, end-to-end latency for non-streaming calls and agents. Set a target per surface, for example 99% of chat requests with TTFT under 1 s over 28 days, which gives an error budget of 1% of requests. Alert when the budget is being spent fast (burn-rate alerts), and slow down risky releases when it is nearly gone. Exclude or separately track requests whose latency the user chose, such as very long outputs.

</details>

<details>
<summary><b>Q24. How do you detect drift in an LLM application?</b></summary>

Compare recent traffic with a reference period on input features (length, language, topic mix from a classifier, embedding distribution) and output features (length, refusal rate, tool use, judge scores). Use the population stability index for distributions (below 0.1 stable, 0.1–0.25 moderate, above 0.25 large) or a distance between embedding distributions. In [8.12.6](#8126-canary-releases-and-drift), 30% longer prompts gave a PSI of 0.17, and a product launch that added a new topic gave 2.04. Drift tells you where to look; confirm impact by running evals on recent samples and adding new cases to the eval set.

</details>

<details>
<summary><b>Q25. Your GPU bill is high. Where do you look?</b></summary>

GPU utilization first: idle or lightly loaded replicas are the most common waste. Then: right-size the model (a smaller or quantized model may pass evals), raise batch sizes and concurrency within the SLO, enable prefix caching for shared prompts, scale down at night or use serverless for spiky workloads, consolidate several fine-tuned variants onto one base model with LoRA adapters, move batch work to off-peak or cheaper capacity, use reserved or spot capacity where interruptions are tolerable, and compare with the API cost per request for the same task. A cost dashboard with GPU-hours per 1,000 requests by model and feature shows which change matters most.

</details>

<details>
<summary><b>Q26. What should a cost dashboard for an LLM platform show?</b></summary>

Spend by provider, model, feature and tenant over time; cost per request and per successful task; token mix (input, cached, output) for APIs; GPU-hours, utilization and cost per 1,000 requests for self-hosted models; cache hit rates; the share of traffic on each model tier from the router; and a forecast against budget. Annotate releases on the timeline so cost jumps can be tied to changes, and alert on week-over-week increases per feature.

</details>

### Energy and power

<details>
<summary><b>Q27. How much energy does one LLM request use, and what decides it?</b></summary>

Published figures for a short text prompt are a fraction of a watt-hour: Google measured 0.24 Wh for the median Gemini Apps text prompt in May 2025, and Epoch AI estimated about 0.3 Wh for a typical GPT-4o query. The figure depends on four things. Tokens: energy per response is roughly input tokens times prefill energy per token plus output tokens times decode energy per token, and decode usually dominates for chat, so a reasoning answer of 7,000 tokens costs far more than a 600-token chat answer (about 23× in ML.ENERGY's measurements on one model). Energy per token: lower for smaller or quantized models and for larger batches, up to the point where the GPU is fully used. The measurement boundary: counting only the accelerators misses host CPUs and memory, idle machines kept for spikes, and cooling (Google's full-stack figure is 1.72× its accelerator energy). The task: an agent that makes 20 model calls uses at least 20 requests' worth, and more when each call resends the growing conversation as input (prefix caching recovers much of that). Say which of these a number includes before comparing it with another.

</details>

<details>
<summary><b>Q28. Data centres are short of power. How does that change how you serve models?</b></summary>

When a site's power is fixed, the number of users it can serve is set by throughput per watt (tokens per joule), so energy efficiency becomes capacity, not only a cost or carbon issue. In practice: batch up to the latency SLO, since energy per token falls until the GPU is saturated; use the smallest or quantized model that passes evals; route easy requests away from reasoning models and cap reasoning tokens and agent steps; cache prefixes and repeated answers; move batch jobs to hours or regions with spare capacity; and track energy per request (or GPU-seconds per request as a proxy) on the same dashboard as cost and latency. For a company buying API access, the effect shows up as rate limits, capacity reservations and prices for reasoning-heavy models, so plan fallbacks and keep the ability to switch models ([8.7](#electricity-and-power), [8.12.9](#8129-energy-per-request-and-a-sites-power-budget)).

</details>

### Model pinning

<details>
<summary><b>Q29. Alias or pinned model ID in production: which do you use, and why?</b></summary>

A pinned snapshot ID. An alias can be moved to a new model by the provider, so behaviour changes without a deploy, your eval results stop describing what is running, and rollback means nothing because you never chose the version. With a snapshot, a model change happens only through your own release process: evals, shadow traffic, canary. Know each provider's scheme: on the Claude API every ID from the 4.6 generation on (such as `claude-sonnet-4-6`) is a fixed snapshot even though it has no date, while older models have dated IDs plus undated aliases; OpenAI pins with dated snapshots; Gemini's `-latest` names change with every release, with 2 weeks' notice; on Hugging Face, pin a full commit hash, not `main` or a tag. Use aliases for prototypes, internal tools and for trying new models. Also log the model the response reports, so you can check what actually served each request.

</details>

<details>
<summary><b>Q30. Your pinned model retires in 60 days. What's your plan?</b></summary>

Week 1: find every place the ID is used (config, code, Bedrock or Gemini Enterprise Agent Platform deployments, which may have different retirement dates; the provider's usage export helps), choose the replacement the provider recommends or another candidate, and read its migration guide for removed parameters and behaviour changes. Weeks 1–3: run the offline eval set on the new model with the current prompts, look at the failures, and adjust prompts or output parsing where needed; compare cost and latency too. Weeks 3–5: shadow traffic, then a canary with automatic rollback to the old ID, which still works. Promote with at least two weeks left, so there is time to fix a problem found late. Afterwards, remove the old ID from config and add a scheduled check that warns long before the next retirement.

</details>

<details>
<summary><b>Q31. You pinned the model, but outputs changed anyway. Why?</b></summary>

Check, in order: something you control changed (a prompt or tool description, the SDK or API version, sampling settings, retrieved context, the output parser), which the request logs and config history show; the inputs changed (new kinds of user requests, different documents in the index); the provider's serving stack changed around fixed weights (Anthropic's docs say the router, safety classifiers and sampling logic can change, and its September 2025 postmortem describes three infrastructure bugs that lowered quality without a change of model ID); or for self-hosted models, the engine version, precision, quantization, batch size or GPU changed (in [8.12.10](#81210-pinning-model-versions), switching GPT-2 from float32 to bfloat16 changed greedy output on every prompt tested). Remember that outputs vary between identical requests anyway, so compare eval score distributions over many requests before concluding anything. Then confirm with the logged model ID, a fixed regression set run against the old and current setup, and the provider's status page.

</details>

### Adapters and hardware

<details>
<summary><b>Q32. How do you serve many fine-tuned variants of one model?</b></summary>

Fine-tune them as LoRA adapters on one base model and serve them together:
- **The base weights are loaded once.** Each adapter adds only its low-rank matrices, usually tens of MB, so one GPU can hold many.
- **Requests for different adapters are batched together.** The engine applies each request's adapter inside the shared batch, as in [S-LoRA](https://arxiv.org/abs/2311.03285) and [Punica](https://arxiv.org/abs/2310.18547). vLLM supports this with `--enable-lora`, a limit on adapters per batch, and a limit on adapter rank.
- **Costs:**
  - some throughput, since the adapter matrices add work to every step;
  - memory for the adapters held on the GPU;
  - a delay when an adapter not in memory has to be loaded.

Merge an adapter into the base weights instead when one variant gets most of the traffic and needs the lowest latency. Version each adapter like a model (training data, eval results), and log which adapter served each request. This is the cheapest way to give each customer or task its own model without one deployment per variant ([topic 9](09-fine-tuning.md)).

</details>

<details>
<summary><b>Q33. How would you choose a GPU, and how many, for serving a model?</b></summary>

Work through the constraints in order, with the formulas in [8.4](#84-gpu-memory-and-the-formulas-behind-it):
1. **Memory capacity:** weights at the chosen precision, plus the KV cache for the concurrency you need at your context length, plus overhead. If one GPU can't hold that, you need tensor parallelism, which needs fast links between GPUs (NVLink).
2. **Memory bandwidth:** sets the time per output token at small batch sizes (weights ÷ bandwidth). An 8B model in BF16 on an H100 (3.35 TB/s) needs at least 4.8 ms a step.
3. **Format support:** FP8 or INT4 kernels for your engine and GPU generation, if you plan to quantize.
4. **Throughput per dollar:** load-test the real model on the candidate GPUs at your prompt and output lengths, take the highest throughput that meets the latency SLO, and divide the hourly price by it ([8.12.8](#8128-serving-an-open-model-with-vllm)).
5. **Count:** peak requests per second ÷ requests per second per replica, plus headroom for a failed replica and for cold starts, with at least two replicas.
6. **Availability:** what you can actually get in your regions, on demand or reserved.

A cheaper GPU with less memory can be the better buy for a small model, and a larger one can be cheaper per token for a big model, because it fits larger batches.

</details>

## 8.12 Code

All scripts are in [`code/08_deployment/`](code/08_deployment/) and were run on 13 Dec 2026 on an Apple M3 laptop with 8 GB of memory, then re-run on 20 Dec 2026; output is shown under each, and timings vary between runs. None needs an API key or a data-centre GPU. 8.12.8 needs an NVIDIA GPU and was not run. 8.12.9 was added and run on 16 Dec 2026, and 8.12.10 on 20 Dec 2026.

### 8.12.1 GPU memory calculator

File: [`gpu_memory.py`](code/08_deployment/gpu_memory.py)

```python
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
```

```text
gpt2, 201 tokens in FP16: measured KV cache 7,409,664 bytes, formula 7,409,664 bytes

Model           FP16 weights    INT8    INT4  KV per token  KV for 8k tokens
Qwen2.5-3B            6.2 GB   3.1 GB   1.5 GB        36 KiB          0.30 GB
Qwen3-4B              8.0 GB   4.0 GB   2.0 GB       144 KiB          1.21 GB
Llama-3.1-8B         16.1 GB   8.0 GB   4.0 GB       128 KiB          1.07 GB
Llama-3.1-70B       141.2 GB  70.6 GB  35.3 GB       320 KiB          2.68 GB

Without grouped-query attention (32 KV heads instead of 8): 512 KiB per token

Concurrent 4k-token requests that fit (90% of GPU memory, 2 GB overhead per GPU, FP16 KV cache):
  Llama-3.1-8B   FP16/BF16 weights on  24 GB         : KV budget    3.5 GB ->    6 requests
  Llama-3.1-8B   FP16/BF16 weights on  80 GB         : KV budget   53.9 GB ->  100 requests
  Llama-3.1-8B   INT4      weights on  24 GB         : KV budget   15.6 GB ->   29 requests
  Llama-3.1-70B  FP16/BF16 weights on  80 GB         : KV budget  -71.2 GB -> does not fit
  Llama-3.1-70B  INT4      weights on  80 GB         : KV budget   34.7 GB ->   25 requests
  Llama-3.1-70B  FP16/BF16 weights on 160 GB (2 GPUs): KV budget   -1.2 GB -> does not fit
  Llama-3.1-70B  FP16/BF16 weights on 320 GB (4 GPUs): KV budget  138.8 GB ->  103 requests
```

The KV cache formula matches the cache gpt2 actually allocated, to the byte. Llama 3.1 70B in BF16 doesn't fit on one 80 GB GPU, and on two the weights and the 2 GB of overhead on each GPU already need 1.2 GB more than the 90% that may be used, so nothing is left for the KV cache. Qwen2.5-3B's cache is a quarter of Qwen3-4B's because it has 2 KV heads instead of 8.

### 8.12.2 Batching and KV cache allocation

File: [`batching_sim.py`](code/08_deployment/batching_sim.py). The scheduling loop:

```python
def simulate(arrivals, out_len, continuous: bool):
    n = len(arrivals)
    t, nxt = 0.0, 0
    queue, running = [], {}                    # running: request -> tokens still to generate
    first_token, done = np.full(n, np.nan), np.full(n, np.nan)
    busy_slots = steps = 0
    while nxt < n or queue or running:
        while nxt < n and arrivals[nxt] <= t:
            queue.append(nxt)
            nxt += 1
        if not running and not queue:
            t = arrivals[nxt]                   # idle until the next arrival
            continue
        if continuous or not running:          # static batching admits only when the batch is empty
            joined = []
            while queue and len(running) < MAX_BATCH:
                r = queue.pop(0)
                running[r] = out_len[r]
                joined.append(r)
            if joined:
                t += PREFILL_MS                 # process the new prompts, producing their first token
                for r in joined:
                    first_token[r] = t
                    running[r] -= 1
        t += STEP_BASE_MS + STEP_PER_SEQ_MS * len(running)
        busy_slots += sum(1 for v in running.values() if v > 0)
        steps += 1
        for r in list(running):
            if running[r] <= 0:
                continue                        # finished, waiting for the rest of a static batch
            running[r] -= 1
            if running[r] == 0:
                done[r] = t                     # recorded once, when the last token is produced
                if continuous:
                    del running[r]
        if not continuous and all(v <= 0 for v in running.values()):
            running.clear()                     # the whole batch finishes together
    latency = done - arrivals
    ttft = first_token - arrivals
    return {"throughput": out_len.sum() / (np.nanmax(done) / 1000),
            "ttft_p50": np.median(ttft), "ttft_p95": np.percentile(ttft, 95),
            "lat_p50": np.median(latency), "lat_p95": np.percentile(latency, 95),
            "slots_used": busy_slots / (steps * MAX_BATCH)}
```

```text
One GPU, batch up to 32; 2,000 requests, median output 150 tokens (long tail to 1,500)
Mean output 207 tokens; a full batch serves at most 7.2 requests/s

Load      Batching     tokens/s  TTFT p50  TTFT p95  latency p50  latency p95  slots used
  1 req/s  static            203     3.57s    14.00s        6.49s       18.81s          9%
  1 req/s  continuous        203     0.03s     0.04s        1.98s        7.82s          9%
  3 req/s  static            364   195.18s   422.76s      203.42s      426.71s         24%
  3 req/s  continuous        601     0.03s     0.05s        2.44s        9.70s         30%
  6 req/s  static            360   355.88s   756.96s      359.61s      760.90s         24%
  6 req/s  continuous       1153     0.19s     6.41s        4.68s       15.94s         82%

KV cache for 411,224 tokens (Llama-3.1-8B on 80 GB); prompts 200-1,500 tokens, max length 4,096:
  contiguous (reserve max length)     100 requests at once, 26% of reserved memory holds tokens
  paged, 16-token blocks              387 requests at once, 99% of reserved memory holds tokens
  paged, 64-token blocks              379 requests at once, 97% of reserved memory holds tokens
```

Static batching tops out at about 360 tokens a second because every batch waits for its longest sequence: only 24% of batch slots do useful work. At 3 requests a second it is already overloaded, and its queue grows. Continuous batching serves 6 requests a second with a median time to first token of 0.19 s. At 1 request a second both deliver the same throughput, but static batching makes requests wait for the running batch (3.6 s median TTFT). Reserving the maximum length per request wastes three quarters of the KV cache; paged blocks fit almost four times as many requests.

### 8.12.3 Quantization

File: [`quantization.py`](code/08_deployment/quantization.py)

```python
def fake_quantize(model, bits: int, scheme: str, group: int = 128):
    """Round each Linear weight to `bits` with symmetric scales per tensor, per row, or per group."""
    qmax = 2 ** (bits - 1) - 1
    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear):
            w = mod.weight.data
            if scheme == "tensor":
                scale = w.abs().max() / qmax
                mod.weight.data = (w / scale).round().clamp(-qmax - 1, qmax) * scale
            elif scheme == "row":
                scale = w.abs().amax(dim=1, keepdim=True) / qmax
                mod.weight.data = (w / scale).round().clamp(-qmax - 1, qmax) * scale
            else:
                g = w.reshape(w.shape[0], -1, group)
                scale = g.abs().amax(dim=2, keepdim=True) / qmax
                mod.weight.data = ((g / scale).round().clamp(-qmax - 1, qmax) * scale).reshape(w.shape)
    return model
```

```text
facebook/opt-125m, 125M parameters, perplexity on 3,620 tokens of 01-llm-basics.md

Variant                                    size  perplexity  tokens/s (CPU)
FP32                                     501 MB       60.04              94
INT8 dynamic (real kernels)              285 MB       62.24              78
INT8 simulated, per row                       -       60.11               -
INT4 simulated, one scale per tensor          -     5151.66               -
INT4 simulated, per row                       -      118.97               -
INT4 simulated, groups of 128                 -       75.36               -

The token embedding (38.6M parameters, 154 MB in FP32) is shared with the output layer.
Dynamic INT8 keeps the embedding in FP32 and adds an INT8 copy for the output layer; the simulated
variants round the shared matrix, so they quantize the embedding too.
```

Rounding to INT8 changes perplexity very little. INT4 needs fine-grained scales: one scale per tensor destroys the model, per row roughly doubles perplexity, and groups of 128 add about 26%. A model this small is sensitive to quantization; large models lose less. The text is the first 12,000 characters of [topic 1](01-llm-basics.md), so the perplexities shift slightly when that file is edited; these are from the 26 Dec 2026 run. The real INT8 kernels gave no speedup here (78 tokens a second against 94 for FP32 in this run; timings vary between runs): at batch size 1 on a laptop CPU, a 125M-parameter model's time goes to per-token overhead rather than reading weights.

### 8.12.4 Speculative decoding

File: [`speculative.py`](code/08_deployment/speculative.py)

```python
def speculative_greedy(ids: torch.Tensor, new_tokens: int, k: int):
    """Returns the generated ids, the number of target forward passes, and tokens accepted from the draft."""
    start, passes, accepted = ids.shape[1], 0, 0
    while ids.shape[1] - start < new_tokens:
        proposal = ids
        for _ in range(k):                                           # draft proposes k tokens, one at a time
            nxt = no_eos(draft(proposal).logits[:, -1]).argmax(-1, keepdim=True)
            proposal = torch.cat([proposal, nxt], dim=1)
        logits = no_eos(target(proposal).logits)                     # one target pass scores every position
        passes += 1
        choice = logits[:, ids.shape[1] - 1:].argmax(-1)             # target's own token at each position
        drafted = proposal[:, ids.shape[1]:]
        n = 0
        while n < k and drafted[0, n] == choice[0, n]:
            n += 1
        accepted += n
        ids = torch.cat([ids, drafted[:, :n], choice[:, n:n + 1]], dim=1)   # matches, then the target's correction
    return ids[:, :start + new_tokens], passes, accepted
```

```text
Part 1: manual speculative decoding, 48 new tokens per prompt, greedy

  k  target passes  draft tokens accepted  tokens per target pass  same output
  2            127           168 of 254                     2.27        6/6
  4            102           199 of 408                     2.82        6/6
  6             92           215 of 552                     3.13        6/6

Part 2: Hugging Face assisted generation vs plain generation (CPU, KV cache, 48 tokens)

  plain       15.5 tokens/s
  assisted    19.8 tokens/s   (1.28x)
```

All outputs match the target model's own greedy output. A larger k accepts more tokens per target pass but wastes more draft work: at k = 6, 215 of 552 drafted tokens were kept. The built-in version was 1.28× faster on CPU in this run (1.34× on 13 Dec; timings vary between runs). GPU speedups are usually larger, because there the target pass over several tokens costs almost the same as over one.

### 8.12.5 Cost per 1,000 requests

File: [`cost_compare.py`](code/08_deployment/cost_compare.py)

```python
IN_TOKENS, OUT_TOKENS = 1500, 300                     # per request (a RAG answer)
API = {"Claude Haiku 5.5": (0.10, 0.50), "Claude Sonnet 5.5": (2.00, 10.00)}   # $ per million input / output tokens
GPU_PER_HOUR = 4.50                                   # assumed on-demand price of one 80 GB GPU; check current prices
GPU_REQ_PER_S = 10                                    # assumed requests/s for an 8B model at the latency target
MIN_REPLICAS = 2                                      # always on, so one failure doesn't take the service down


def api_cost_per_1k(price_in: float, price_out: float) -> float:
    return 1000 * (IN_TOKENS * price_in + OUT_TOKENS * price_out) / 1e6


def gpu_cost_per_1k(utilization: float, req_per_s: float = GPU_REQ_PER_S) -> float:
    return 1000 * GPU_PER_HOUR / (req_per_s * 3600 * utilization)
```

```text
Part 1: opt-125m, 64 new tokens per request, priced at $0.10/hour

device  batch  requests/s  tokens/s  latency  $ per 1,000 requests
cpu         1         1.5        93    0.68s                0.0190
cpu         4         1.8       117    2.18s                0.0152
cpu         8         3.6       231    2.22s                0.0077
cpu        16         6.4       409    2.50s                0.0043
cpu        32         8.9       570    3.59s                0.0031
cpu        64        11.2       717    5.72s                0.0025
mps         1         0.8        52    1.22s                0.0340
mps         4         2.5       160    1.60s                0.0111
mps         8         3.5       226    2.27s                0.0079
mps        16         9.4       602    1.70s                0.0030
mps        32        17.4      1112    1.84s                0.0016
mps        64        23.0      1470    2.79s                0.0012

Part 2: 1,500 input + 300 output tokens per request
Assumed GPU: $4.50/hour, 10 requests/s at full load, 2 replicas minimum

  Claude Haiku 5.5               $  0.300 per 1,000 requests
  Claude Sonnet 5.5              $  6.000 per 1,000 requests

  Self-hosted 8B model           utilization  $ per 1,000
                                         10%        1.250
                                         25%        0.500
                                         50%        0.250
                                         90%        0.139

  Sensitivity at 50% utilization: 5 req/s -> $0.500, 10 req/s -> $0.250, 20 req/s -> $0.125
  2 GPUs cost $216/day; equal to Claude Haiku 5.5 at 720,000 requests/day
  2 GPUs cost $216/day; equal to Claude Sonnet 5.5 at 36,000 requests/day
  Capacity of 2 GPUs: 1,728,000 requests/day at full load
```

Part 1 is measured: batching 64 requests gave about 8× the throughput of one request on the CPU and 28× on the Apple GPU, cutting cost per request by the same factors, while each request took longer. Timings vary between runs: on 13 Dec batch 8 on the Apple GPU ran slower than batch 4, and on 20 Dec it didn't. Part 2 uses assumed GPU prices and throughput: self-hosting beats Claude Haiku 5.5 only above about 42% utilization, and two always-on replicas need 720,000 requests a day to cost less than Haiku. Against Sonnet 5.5 the break-even is 36,000 requests a day, if a small model's quality is good enough for the task.

### 8.12.6 Canary releases and drift

File: [`release.py`](code/08_deployment/release.py)

```python
def run_canary(p_old: float, p_new: float, rng) -> tuple[str, int]:
    """Returns the decision ('rolled back at 5%', 'promoted', 'held at 50% ...') and requests the canary served."""
    bad_new = n_new = bad_old = n_old = 0
    for share in STAGES:
        n_c = int(REQUESTS_PER_STAGE * share)
        n_b = REQUESTS_PER_STAGE - n_c
        bad_new += rng.binomial(n_c, p_new)
        n_new += n_c
        bad_old += rng.binomial(n_b, p_old)
        n_old += n_b
        if z_worse(bad_new, n_new, bad_old, n_old) > Z_ROLLBACK:
            return f"rolled back at {share:.0%}", n_new
    if upper_bound_diff(bad_new, n_new, bad_old, n_old) < MARGIN:
        return "promoted", n_new
    return "held at 50% for more data", n_new


def psi(reference, current, bins) -> float:
    """Population stability index: sum over bins of (cur - ref) * ln(cur / ref)."""
    ref = np.histogram(reference, bins)[0] / len(reference)
    cur = np.histogram(current, bins)[0] / len(current)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))
```

```text
Canary: baseline bad-outcome rate 4.0%, stages 1%, 5%, 25%, 50%, 100,000 requests per stage; counts out of 500 simulated releases

  same quality               promoted 491, rolled back at 50% 4, rolled back at 25% 2, rolled back at 1% 2, rolled back at 5% 1
                             median canary requests 81,000, extra bad outcomes 0
  slightly worse (+0.5 pt)   rolled back at 25% 306, rolled back at 5% 149, rolled back at 1% 35, rolled back at 50% 10
                             median canary requests 31,000, extra bad outcomes 155
  worse (+1 pt)              rolled back at 5% 331, rolled back at 1% 138, rolled back at 25% 31
                             median canary requests 6,000, extra bad outcomes 60
  much worse (+4 pt)         rolled back at 1% 500
                             median canary requests 1,000, extra bad outcomes 40

Drift (PSI against the reference week; < 0.1 stable, 0.1-0.25 moderate, > 0.25 large):
  next week, same traffic    prompt length 0.001 (stable); topics 0.000 (stable)
  prompts 30% longer         prompt length 0.168 (moderate shift: investigate); topics 0.000 (stable)
  new product launch         prompt length 0.001 (stable); topics 2.040 (large shift: alert)
```

The bigger the regression, the earlier it is caught and the fewer users see it: a 4-point regression is stopped at 1% after 1,000 canary requests (about 40 extra bad outcomes). A 0.5-point regression is caught too, mostly at 25%. Testing at four stages gives about a 2% chance of rolling back a release that is just as good (9 of 500). The topic PSI for the launch is very large because "warranty" didn't exist in the reference week.

### 8.12.7 Tests

File: [`test_deployment.py`](code/08_deployment/test_deployment.py)

```text
$ pytest -q test_deployment.py
9 passed in 4.01s
```

The tests check the KV cache formula for Llama 3.1 8B, that INT4 weights leave room for more than four times as many requests on 24 GB, that continuous batching beats static batching on throughput and p95 latency, that static batching records each request's own finish time (an earlier version timed every request at the end of its batch), that paged allocation fits more than three times as many requests, the cost formulas, PSI on equal and shifted distributions, and that the canary rolls back a bad release every time.

### 8.12.8 Serving an open model with vLLM

Not run (vLLM needs a Linux machine with a supported GPU). Commands from the vLLM [quickstart](https://github.com/vllm-project/vllm/blob/main/docs/getting_started/quickstart.md) and [speculative decoding docs](https://github.com/vllm-project/vllm/blob/main/docs/features/speculative_decoding/draft_model.md):

```bash
pip install vllm
vllm serve Qwen/Qwen2.5-3B-Instruct --max-model-len 8192            # OpenAI-compatible server on port 8000

# with a draft model for speculative decoding
vllm serve Qwen/Qwen3-4B-Thinking-2507 --max-model-len 2048 \
    --speculative-config '{"model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 5, "method": "draft_model"}'

curl -s localhost:8000/metrics | grep -E "vllm:(num_requests_waiting|kv_cache_usage_perc|time_to_first_token)"
```

A load test that measures throughput and TTFT at several concurrency levels, the core of the build project:

```python
import asyncio, time
from openai import AsyncOpenAI

client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="unused")


async def one(prompt: str):
    start, first = time.perf_counter(), None
    stream = await client.chat.completions.create(model="Qwen/Qwen2.5-3B-Instruct", max_tokens=300, stream=True,
                                                  messages=[{"role": "user", "content": prompt}])
    async for chunk in stream:
        if first is None and chunk.choices and chunk.choices[0].delta.content:
            first = time.perf_counter() - start
    return first, time.perf_counter() - start


async def load_test(concurrency: int, n: int = 200):
    sem = asyncio.Semaphore(concurrency)
    async def limited(i):
        async with sem:
            return await one(f"Summarize the refund policy for order {i} in three sentences.")
    start = time.perf_counter()
    results = await asyncio.gather(*(limited(i) for i in range(n)))
    wall = time.perf_counter() - start
    ttfts = sorted(r[0] for r in results)
    print(f"concurrency {concurrency:>3}: {n / wall:5.1f} req/s, TTFT p50 {ttfts[n // 2]:.2f}s p95 {ttfts[int(n * .95)]:.2f}s")
    return n / wall


for c in (1, 8, 32, 128):
    asyncio.run(load_test(c))
```

Cost per 1,000 requests = GPU price per hour ÷ (requests per second × 3,600) × 1,000, using the highest concurrency that still meets the latency SLO.

### 8.12.9 Energy per request and a site's power budget

File: [`energy.py`](code/08_deployment/energy.py). Tests: [`test_energy.py`](code/08_deployment/test_energy.py).

The inputs are published measurements, not values measured on this laptop. Accelerator energy per output token comes from ML.ENERGY's Table 1 for Qwen 3 32B on one B200 GPU (0.151 J per token for chat at batch 512, 0.209 J at batch 128, 0.312 J for reasoning). The factors that turn accelerator energy into energy at the meter come from Google's breakdown of its 0.24 Wh prompt. The agent workload, average site load, electricity price and GPU rental price are assumptions marked in the file.

```python
HOST_RATIO = 0.06 / 0.14      # host CPU + DRAM energy per unit of accelerator energy
IDLE_SHARE = 0.02 / 0.20      # idle reserve energy per unit of active (accelerator + host) energy
PUE = 1.09                    # Google fleet average; facility energy / IT energy


def full_stack_wh(accel_wh, host_ratio=HOST_RATIO, idle_share=IDLE_SHARE, pue=PUE):
    """Accelerator energy -> energy at the data centre's meter."""
    active = accel_wh * (1 + host_ratio)
    return active * (1 + idle_share) * pue


WORKLOADS = [
    Workload("chat answer, batch 512", 1, 627, 0.151),
    Workload("chat answer, batch 128", 1, 627, 0.209),
    Workload("reasoning answer", 1, 7035, 0.312),
    Workload("agent task, 20 calls", 20, 627, 0.209),   # ASSUMED: 20 chat-sized calls
]


def requests_per_day(wh_per_request, site_mw=SITE_MW, avg_load=AVG_LOAD):
    wh_per_day = site_mw * 1e6 * avg_load * 24
    return wh_per_day / wh_per_request
```

```text
Check: Google's accelerator energy 0.14 Wh -> full stack 0.240 Wh (Google reports 0.24 Wh)
Full-stack factor: 1.71x the accelerator energy

workload                  accel Wh  total Wh  x chat    requests/day at 100 MW
chat answer, batch 512       0.026     0.045     1.0            31,966,814,556
chat answer, batch 128       0.036     0.062     1.4            23,095,641,139
reasoning answer             0.610     1.044    23.2             1,378,875,814
agent task, 20 calls         0.728     1.247    27.7             1,154,782,057

A site serving 10 billion requests a day needs, on average:
  chat answer, batch 512        19 MW
  chat answer, batch 128        26 MW
  reasoning answer             435 MW
  agent task, 20 calls         520 MW

Electricity for one GPU-hour at full load: 1.71 kWh, $0.137, 2.7% of a $5.00 rental
  at $0.05/kWh: 1.7%
  at $0.15/kWh: 5.1%
  at $0.30/kWh: 10.3%
```

What the output shows:
- **The factors reproduce Google's figure:** 0.14 Wh of accelerator energy becomes 0.240 Wh at the meter, and the factor of 1.71 matches the 1.72 in Google's paper.
- **Batch size:** running the same chat workload at batch 128 instead of 512 uses 1.4× the energy per answer.
- **Reasoning and agents:** a reasoning answer uses 23× the energy of a chat answer, and the same 100 MW site serves 23× fewer of them. Moving 10 billion daily requests from chat to reasoning would take the power from about 19 MW to about 435 MW.
- **Electricity vs rental:** electricity is about 3% of the cost of a rented GPU-hour at $0.08 per kWh and still about 10% at $0.30, so power limits capacity more than it adds to cost per request.

The chat figure (0.045 Wh) is lower than Google's 0.24 Wh because a 32B model on one new GPU is smaller than the models behind a consumer assistant, and Google's median includes its own mix of hardware and prompts. The agent row understates real agents, whose context grows with each call. Use the script to compare options under stated assumptions, not as a measurement.

```text
$ pytest -q test_energy.py
4 passed in 0.18s
```

The tests check that the factors reproduce Google's 0.24 Wh and 1.72×, that the workloads reproduce ML.ENERGY's 95 J and 2,192 J per response and the 23× ratio, that site capacity is inversely proportional to energy per request, and that electricity stays under 5% of GPU rental at industrial prices.

### 8.12.10 Pinning model versions

File: [`pinning.py`](code/08_deployment/pinning.py). Tests: [`test_pinning.py`](code/08_deployment/test_pinning.py). Parts 1 and 2 use the standard library; part 3 loads GPT-2 small from the local Hugging Face cache with `HF_HUB_OFFLINE=1`. Runs in about 20 seconds.

Part 1 checks a deployment config against the rules in [8.8](#pinning-model-versions): aliases, Hugging Face revisions that aren't full commit hashes, retirement dates within 60 days, prompts that no longer match the hash recorded at pin time, and Anthropic services with no API version. The retirement dates are copied from Anthropic's and OpenAI's deprecations pages on 20 Dec 2026, and the date is fixed so the output is reproducible. Part 2 reads a synthetic request log (provider-x and its model names are made up) in which one service calls an alias that the provider moves on 8 Dec. Part 3 loads GPT-2 by its full commit hash, fingerprints the files and records a golden greedy output.

```python
def check_service(s, as_of=AS_OF, warn_days=WARN_DAYS):
    out = []
    model, provider = s["model"], s["provider"]
    resolved = model
    if model.endswith("-latest"):
        out.append(("ALIAS", f"{model} is moved to each new release of the model"))
    elif provider == "anthropic" and model in ANTHROPIC_ALIASES:
        resolved = ANTHROPIC_ALIASES[model]
        out.append(("ALIAS", f"{model} points to the latest snapshot, today {resolved}; pin that ID"))
    elif provider == "openai" and not DATED_OPENAI.match(model):
        out.append(("ALIAS", f"{model} points to a default snapshot that can change; pin a dated ID"))
    if provider == "huggingface":
        rev = s.get("revision")
        if not rev or not FULL_SHA.match(rev):
            out.append(("UNPINNED", f"revision {rev!r} is not a full 40-character commit hash"))
    ...                                   # retirement window, prompt hash, API version


def load_pinned(dtype):
    tok = AutoTokenizer.from_pretrained("gpt2", revision=GPT2_SHA)
    model = AutoModelForCausalLM.from_pretrained("gpt2", revision=GPT2_SHA,
                                                 torch_dtype=getattr(torch, dtype)).eval()
    return tok, model
```

```text
1. Config check on 2026-12-20 (warning window 60 days)

   support-bot       claude-sonnet-4-6                        
      WATCH    claude-sonnet-4-6: earliest retirement date 2027-02-17 is in 59 days; deprecation can be announced at any time
   ticket-triage     claude-haiku-4-5                         
      ALIAS    claude-haiku-4-5 points to the latest snapshot, today claude-haiku-4-5-20251001; pin that ID
      WATCH    claude-haiku-4-5-20251001: earliest retirement date 2026-10-15 has passed; deprecation can be announced at any time
      PROMPT   prompt differs from the version recorded at pin time
      API      no API version pinned (the SDK sets it; pin the SDK version)
   contract-review   claude-opus-4-5-20251101                 
      RETIRES  claude-opus-4-5-20251101 retires on 2027-01-22 (33 days); move to claude-opus-5-5
   doc-summary       claude-opus-4-6                          
      WATCH    claude-opus-4-6: earliest retirement date 2027-02-05 is in 47 days; deprecation can be announced at any time
   search-rerank     gpt-4.1-mini                             
      ALIAS    gpt-4.1-mini points to a default snapshot that can change; pin a dated ID
      RETIRES  gpt-4.1-mini retires on 2027-01-14 (25 days); move to gpt-6-luna
   search-rerank-v2  gpt-4.1-mini-2025-04-14                  
      RETIRES  gpt-4.1-mini-2025-04-14 retires on 2027-01-14 (25 days); move to gpt-6-luna
   classifier        gemini-flash-latest                      
      ALIAS    gemini-flash-latest is moved to each new release of the model
   pii-filter        gpt2                                     
      UNPINNED revision 'main' is not a full 40-character commit hash
   embedder          sentence-transformers/all-MiniLM-L6-v2   
      UNPINNED revision 'c9745ed' is not a full 40-character commit hash
   local-lm          gpt2                                     ok

2. Which model served each request (synthetic log, 20 Nov - 19 Dec 2026)

   service      requested          served             requests  first seen  last seen   valid JSON
   support-bot  claude-sonnet-4-6  claude-sonnet-4-6     6,000  2026-11-20  2026-12-19       98.9%
   extractor    fast-latest        fast-2026-10-01       3,600  2026-11-20  2026-12-07       99.2%
   extractor    fast-latest        fast-2026-12-01       2,400  2026-12-08  2026-12-19       95.8%

3. GPT-2 loaded by full commit hash
   commit recorded by transformers: 607a30d783dfa663caf39e06633721c8d4cfcd7e
   sha256 of model.safetensors:     248dfc3911869ec4...
   sha256 of tokenizer.json:        8414cab924d8b9b3...
   golden output (float32): ' available at the time of purchase.\n\nIf you have any questions about the refund policy, please'

   Same weights in bfloat16: first token where 40 greedy tokens differ from float32
   'The refund policy for damaged items is'   0
   'To reset your password, first'            5
   'The capital of France is'                 12
   'Our quarterly revenue grew because'       2
   'In machine learning, overfitting means'   15
   bfloat16 output for the golden prompt: ' as follows:\n\nIf you are not satisfied with the item, you can return it to us'
```

What the output shows:
- **The config check** finds the three kinds of alias, the two Hugging Face revisions that can move (a branch and a short hash), three services on models with announced retirements (contract-review in 33 days, and both OpenAI services in 25 days: OpenAI retires `gpt-4.1-mini` and its dated snapshot together, so pinning the snapshot doesn't avoid the deadline), an edited prompt, and an Anthropic service with no API version. The `WATCH` lines are models with no announced retirement whose earliest possible retirement date is near or past: `claude-haiku-4-5-20251001`'s passed in October, so a deprecation notice with 60 days to move can arrive at any time.
- **The request log** shows the pinned service served by one model all month, and the aliased one switching on 8 Dec, with valid JSON falling from 99.2% to 95.8% from that day. The served model is in every response, so logging it is what lets you connect the drop to the switch instead of searching your own changes.
- **The pinned GPT-2** records the commit it loaded and file hashes to check at startup. Its float32 greedy output is the golden output the tests compare against. Loading the same weights in bfloat16 changed the greedy output on all 5 prompts, on the very first token for the golden prompt. Pinning weights doesn't pin outputs: precision, engine version and hardware have to be part of the pin.

## 8.13 Build project

**Serve an open model and measure cost per 1,000 requests**

1. Rent one GPU (24 GB is enough for a 3–8B model in BF16 or INT4) and start vLLM with an instruct model, as in [8.12.8](#8128-serving-an-open-model-with-vllm).
2. Run the load test at concurrency 1, 8, 32 and 128 with prompt and output lengths from your own application. Record throughput, TTFT p50 and p95, and time per output token.
3. Pick the highest concurrency that meets a latency SLO you choose, and compute cost per 1,000 requests from the GPU's hourly price. Compare with an API's cost for the same token counts, and with the estimate from [8.12.5](#8125-cost-per-1000-requests).
4. Repeat with an AWQ or GPTQ 4-bit version of the same model and with prefix caching enabled; measure quality on 50 eval cases for each variant.
5. Scrape `/metrics` into Prometheus or a CSV and plot queue length, KV cache use and TTFT during the load test.
6. Pin the deployment: the model by full commit hash, the vLLM version, precision and quantization. Record golden outputs for 10 fixed prompts and check them when the server starts, as in [8.12.10](#81210-pinning-model-versions).

Done when: you have a table of throughput, TTFT p95, cost per 1,000 requests and eval score for each variant, a recommendation (API or self-hosted, which variant) with the break-even volume, and the plots that justify it.

## Teaching notes

For a lead teaching this topic to analysts and data scientists who know Python, SQL and statistics but are new to LLM serving and GPUs.

### Before you start

- **From topic 1:** tokens, prefill and decode, and time to first token (TTFT). **From topic 4:** evals and the CI gate. **From topic 6:** capacity planning and cost per request.
- **What they already know maps directly:**
  - a canary release is a sequential A/B test with early stopping, so checking at several stages raises the false-alarm rate;
  - the population stability index is the same PSI used for credit-scoring models;
  - self-hosting against an API is a break-even analysis of fixed against variable cost;
  - the memory formulas are unit arithmetic: parameters × bytes, tokens × bytes per token.
- **Hardware and operations terms to explain the first time they appear:**
  - GPU memory (capacity in GB) and memory bandwidth (GB read per second);
  - FLOPs;
  - a replica;
  - a container and Kubernetes;
  - a Prometheus metric;
  - an SLO and an error budget.

### Common misconceptions

| Belief | What is true | Where |
| --- | --- | --- |
| The GPU's compute speed sets how fast tokens come out | At small batch sizes, memory bandwidth does: each step reads all the weights. An 8B model in BF16 on an H100 needs at least 4.8 ms a step | [8.4](#84-gpu-memory-and-the-formulas-behind-it) |
| The model's size decides how many users a GPU can serve | Usually the KV cache does: Llama 3.1 8B fits 6 concurrent 4k-token requests on 24 GB, 100 on 80 GB | [8.12.1](#8121-gpu-memory-calculator) |
| Self-hosting is cheaper than an API | Only at high, steady use: two always-on GPUs cost as much as 720,000 Haiku 5.5 requests a day | [8.12.5](#8125-cost-per-1000-requests) |
| Quantization makes a model faster | Only with kernels written for the format; the INT8 model in 8.12.3 was no faster on CPU. And 4-bit with one scale per tensor broke the model | [8.12.3](#8123-quantization) |
| Speculative decoding trades quality for speed | With greedy decoding the output is identical; with sampling a rejection rule keeps the target's distribution | [8.12.4](#8124-speculative-decoding) |
| Pinning the model ID or weights pins the outputs | Precision, engine version and the provider's serving stack can still change them: bfloat16 changed GPT-2's output on all 5 prompts | [Pinning model versions](#pinning-model-versions) |

### The hardest idea, explained

**Why decoding is limited by memory bandwidth, and why batching helps until the KV cache gets in the way.**

To generate one token, the GPU reads every weight of the model from memory once. For an 8B model in BF16 that is 16 GB. An H100 reads 3.35 TB a second, so one step takes at least 16 ÷ 3,350 s ≈ 4.8 ms, about 200 tokens a second for one user. The arithmetic for one token is small; the GPU's compute units spend most of the step waiting for data.

A teaching analogy: a librarian has to walk the whole library once per step, whatever happens. Handing out one book per walk wastes the walk; carrying requests for 32 readers costs nearly the same walk. That is batching: the weights read in one step serve every sequence in the batch.

The catch is that each sequence also has its own KV cache, and the step reads that too. For Llama 3.1 8B, a 4k-token context holds 0.54 GB of KV cache. Step time ≈ (weights + batch × KV cache) ÷ bandwidth:

| Batch | Step time | Tokens per second | If only weights were read |
| --- | --- | --- | --- |
| 1 | 4.95 ms | 202 | 209 |
| 8 | 6.08 ms | 1,317 | 1,669 |
| 32 | 9.92 ms | 3,225 | 6,675 |
| 64 | 15.05 ms | 4,252 | 13,350 |

At batch 32 the KV cache reads (17 GB) are larger than the weights (16 GB). Batching still raises throughput, but by less than the batch size, and long contexts shrink the gain further. This is a lower bound from bandwidth alone, computed for this note on 20 Dec 2026; real engines are slower.

Three practical consequences:
- **Quantizing weights speeds up small batches**, because there are fewer bytes to read each step.
- **Grouped-query attention and an FP8 KV cache** matter most for long contexts and large batches.
- **Throughput per GPU depends on your prompt lengths**, so a vendor benchmark at 128-token prompts says little about a RAG app at 4k tokens. Load-test with your own lengths.

### Exercises

**1. By hand: will it fit, and how fast?** A 7.24B-parameter model with 32 layers, 8 KV heads and head dimension 128 is served in BF16 on a 48 GB GPU with 864 GB/s of memory bandwidth. Use 90% of memory, 2 GB of overhead, and GB = 10⁹ bytes. How many concurrent 8k-token requests fit? How many with an FP8 KV cache? What is the lower bound on time per step at batch 1?

<details>
<summary>Answer</summary>

- Weights: 7.24 × 2 = **14.48 GB**.
- KV cache per token: 2 × 32 × 8 × 128 × 2 bytes = 131,072 bytes (128 KiB). An 8k-token request (8,192 tokens) needs **1.07 GB**.
- KV budget: 48 × 0.9 − 14.48 − 2 = **26.72 GB**, which fits **24 requests**.
- With an FP8 KV cache (1 byte per value), the same budget fits **49 requests**.
- Time per step at batch 1: 14.48 ÷ 864 s ≈ **16.8 ms**, at most about **60 tokens per second** for one user.

If the product needs 50 concurrent 8k-token conversations at 30 tokens per second each, one such GPU with an FP8 KV cache just fits the memory. Check the speed at batch 49 with a load test, since the KV cache reads add to every step. Computed on 20 Dec 2026 with the formulas in [`gpu_memory.py`](code/08_deployment/gpu_memory.py).

</details>

**2. Change a script: a canary at low traffic, and a looser rollback threshold.** [`release.py`](code/08_deployment/release.py) simulates 500 releases with 100,000 requests per stage and rolls back at z > 2.33. Predict what happens to a release of equal quality, and to one 0.5 points worse, when (a) `REQUESTS_PER_STAGE = 10_000`, and (b) traffic stays at 100,000 but `Z_ROLLBACK = 1.64`.

<details>
<summary>Answer</summary>

Run on 20 Dec 2026, counts out of 500 simulated releases:

```text
                              equal quality                              0.5 points worse
original (100k, z 2.33)       promoted 491, rolled back 9                rolled back 500, median 31,000 canary requests
(a) 10k per stage             promoted 197, held for more data 277,      held 266, rolled back 228, promoted 6
                              rolled back 26
(b) z 1.64                    promoted 420, rolled back 80               rolled back 500, median 6,000 canary requests
```

- **(a) With a tenth of the traffic, the canary can't decide.** Most good releases end "held at 50% for more data", because the confidence bound is still wider than the 0.5-point margin. Low-traffic products need longer stages, a larger margin, or offline evals that carry more of the decision.
- **(b) A looser threshold catches the small regression after 6,000 canary requests instead of 31,000**, so fewer users see it. But it wrongly rolls back 80 good releases instead of 9: checking four times at a 5% level gives about a 16% false-alarm rate.

The choice between (b) and the original is a trade-off between exposure to bad releases and release velocity. Analysts will recognise it as the multiple-testing problem in sequential A/B tests.

</details>

**3. Design: self-host or API for a classification job.** A team wants to fine-tune and self-host Llama 3.1 8B to tag 2 million support tickets a day (about 800 input and 10 output tokens each). The other option is Claude Haiku 5.5 through the Batch API. Write the decision memo: what would you compare, and what would make you choose each?

<details>
<summary>Answer</summary>

- **API cost:**
  - Haiku 5.5 at batch prices ($0.05 and $0.25 per million tokens): 2M × (800 × 0.05 + 10 × 0.25) ÷ 10⁶ = **$85 a day**.
  - At standard prices, $170.
- **Self-hosted cost:**
  - The minimum of two always-on GPUs at the $4.50 an hour assumed in 8.12.5 is **$216 a day**, before engineering time and on-call.
  - The job is nightly, so one GPU started for the batch is cheaper, if the measured throughput finishes it in time. Classification is mostly prefill (800 tokens in, 10 out), so measure input tokens per second, not output.
- **Quality:**
  - Compare the fine-tuned 8B model and Haiku with prompting on the same labelled set: per-class precision and recall.
  - The fine-tune has to win clearly to be worth running.
- **Reasons to self-host anyway:**
  - ticket text can't leave your environment;
  - volume will grow 10× soon;
  - the team already runs GPU serving.
- **Reasons to use the API:**
  - the cost is lower or close;
  - there is no infrastructure to run;
  - the model upgrades through the normal pinning and eval process.

The memo's answer at these numbers is the Batch API, unless data residency or a clear quality win says otherwise. State the volume at which that changes.

</details>

### How to check understanding

Ask these in a 1:1. A good answer includes the points listed.

1. **"Why does doubling the batch nearly double throughput at batch 8, but not at batch 64?"**
   - At small batches, the weight reads dominate and are shared across the batch.
   - At larger batches, each sequence's KV cache reads grow with the batch and with context length, until they dominate.
   - KV cache memory also caps the batch.
2. **"The canary passed at 1%. Product wants to go straight to 100%. What do you say?"**
   - 1% for one stage is about 1,000 requests, enough to catch only large regressions (the 4-point one).
   - A 0.5-point regression was mostly caught at 25%.
   - Skipping stages saves time at the cost of exposing everyone to a small regression.
3. **"We pinned the weights by hash. After the platform team upgraded vLLM, outputs changed. Is something broken?"**
   - Not necessarily. The engine version, kernels, precision and batch composition can change outputs.
   - Pin the engine version and settings too, and check golden outputs and eval score distributions after every upgrade.

---

[← Back to contents](README.md) · Previous: [← 7. AI security](07-ai-security.md) · Next: [9. Fine-tuning →](09-fine-tuning.md)
