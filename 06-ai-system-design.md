# 6. AI system design

AI system design interviews ask you to design a product around LLM calls: a support assistant, a document pipeline, an agent platform. The model is one component. The interview tests the rest: estimating cost, latency and rate-limit headroom; routing between models; caching; streaming; surviving provider errors with retries, circuit breakers and fallbacks; choosing batch or real-time; isolating tenants; and keeping context within token budgets.

**[Study guide for this topic](study-guides/06-ai-system-design.md)** · [← Back to contents](README.md) · Previous: [← 5. Seven design patterns](05-design-patterns.md) · Next: [7. AI security →](07-ai-security.md)

## Contents

- [6.1 How to run a design interview](#61-how-to-run-a-design-interview)
- [6.2 Reference architecture](#62-reference-architecture)
- [6.3 Key concepts](#63-key-concepts)
- [6.4 Back-of-envelope formulas](#64-back-of-envelope-formulas)
- [6.5 Reliability: errors, retries, fallbacks](#65-reliability-errors-retries-fallbacks)
- [6.6 Latency and cost levers](#66-latency-and-cost-levers)
- [6.7 Three worked designs](#67-three-worked-designs)
- [6.8 Read and watch](#68-read-and-watch)
  - [Videos](#videos)
  - [MOOCs (full online courses)](#moocs-full-online-courses)
  - [Courses, repositories and interactive tools](#courses-repositories-and-interactive-tools)
  - [Practice questions online](#practice-questions-online)
- [6.9 Interview Q&A](#69-interview-qa)
  - [Process and sizing](#process-and-sizing) (Q1–Q4)
  - [Routing, gateways and tenancy](#routing-gateways-and-tenancy) (Q5–Q9)
  - [Reliability](#reliability) (Q10–Q14)
  - [Latency and streaming](#latency-and-streaming) (Q15–Q17)
  - [Batch, queues and long-running work](#batch-queues-and-long-running-work) (Q18–Q20)
  - [Context and budgets](#context-and-budgets) (Q21–Q22)
  - [Full designs](#full-designs) (Q23–Q25)
  - [Load testing and forecasting](#load-testing-and-forecasting) (Q26–Q27)
  - [Analytics designs](#analytics-designs) (Q28)
- [6.10 Code](#610-code)
- [6.11 Build project](#611-build-project)
- [Teaching notes](#teaching-notes)

---

## 6.1 How to run a design interview

| Step | Time (of 45 min) | What to cover |
| --- | --- | --- |
| 1. Requirements | 5 min | Users and use cases; quality bar and how it is measured; latency target (interactive or not); volume and peak; budget; data sensitivity and compliance; which mistakes are costly |
| 2. Estimates | 5 min | Requests per day and at peak, tokens per request, cost per request and per day, rate-limit headroom, concurrency ([6.4](#64-back-of-envelope-formulas)) |
| 3. High-level design | 10 min | The request path from client to model and back; the offline path (ingestion, indexing, evals); storage ([6.2](#62-reference-architecture)) |
| 4. Deep dives | 15 min | Two or three areas the interviewer cares about: retrieval quality, routing, caching, reliability, agents, multi-tenancy |
| 5. Failure modes | 5 min | Provider outage, rate limits, bad outputs, prompt injection, cost spikes, and what the user sees in each case |
| 6. Evals and monitoring | 5 min | Offline eval set and CI gate, online judges, feedback, dashboards and alerts ([topic 4](04-evals.md), [topic 5](05-design-patterns.md#57-llm-observability)) |

State the assumptions you make, say which numbers you would measure first, and name the trade-off each time you choose one option over another.

## 6.2 Reference architecture

```mermaid
flowchart LR
    C[Client] -->|HTTPS, SSE stream| G
    subgraph G [LLM gateway]
        A[Auth, tenant id] --> RL[Rate limits<br/>and token budgets]
        RL --> CA[Cache lookup]
        CA --> RO[Router]
    end
    RO --> O[Orchestrator:<br/>RAG or agent loop]
    O --> V[(Vector DB,<br/>documents)]
    O --> T[Tools / MCP servers]
    O --> P1[Provider A<br/>primary]
    O -.->|fallback| P2[Provider B<br/>other region or platform]
    O --> GR[Output guardrails]
    GR --> C
    Q[(Queue)] --> W[Workers] --> B[Batch API]
    O -.->|long or bulk work| Q
    G -.-> OBS[Traces, metrics, cost]
    O -.-> OBS
```

- **Gateway:** one place for authentication, per-tenant quotas, token budgets, caching, routing, provider keys, retries and fallbacks, and usage logging. Application code calls the gateway, not providers directly.
- **Orchestrator:** builds the prompt (retrieval, memory, tools), runs the RAG flow or agent loop, and applies guardrails.
- **Providers:** the primary model plus a fallback on an independent path (another region, another platform such as Amazon Bedrock or Google Cloud, or another model).
- **Async path:** work that doesn't need an answer within seconds goes on a queue; workers process it, using the Batch API for bulk jobs at half price.
- **Observability:** a trace for every request, with spans and costs ([topic 5](05-design-patterns.md#57-llm-observability)).

## 6.3 Key concepts

| Concept | What it is | What interviewers check |
| --- | --- | --- |
| Model routing | Sending each request to the cheapest model that can handle it: rules, a classifier, or a cascade | How the router is trained and evaluated; what a wrong route costs |
| LLM cascade | Try a cheap model first, check the answer, escalate to a stronger model if the check fails | Needs a reliable check; adds latency on escalation |
| LLM gateway | A service between applications and providers: auth, quotas, caching, routing, retries, fallbacks, logging | Why centralize these instead of putting them in each app |
| Semantic caching | Reusing answers for similar queries | False hits ([topic 5](05-design-patterns.md#54-caching)) |
| Prompt caching | The provider reuses the processed prompt prefix | Prompt order; cache reads don't count toward Claude's input-token rate limit |
| Prefix caching | The same idea in a self-hosted server (vLLM shares KV cache blocks across requests) | Topic 8 |
| Streaming | Sending tokens to the client as they are generated, usually over server-sent events (SSE) | Lower perceived latency; errors can arrive after a 200 response |
| Fallback models | Another model or provider used when the primary fails or is overloaded | Independence of failures; quality differences; testing the fallback path |
| Retries with backoff and jitter | Retrying transient errors after random, growing delays | Which errors to retry; honoring `retry-after`; retry budgets |
| Circuit breaker | Stop calling a failing dependency for a cooldown period, then test it with one request | Prevents piling load on a struggling provider and wasting time on it |
| Timeouts and deadlines | A limit per call and an overall deadline per request | Deadlines passed down to every call |
| Token budgets | Limits on input and output tokens per request, user or tenant | Counting tokens before sending; `max_tokens` includes thinking on models that think |
| Rate limits | Provider limits (Claude: requests, input tokens and output tokens per minute, per model) and your own per-tenant limits | Token bucket; headroom at peak; behaviour when limited |
| Batch vs real-time | Asynchronous bulk processing at lower cost vs immediate responses | Claude's Batch API: 50% cheaper, results within 24 hours |
| Latency metrics | TTFT (time to first token), time per output token, end-to-end latency, p50 and p95 | Which one the user perceives in each interface |
| Throughput vs latency | Requests or tokens per second vs time per request; batching raises throughput and per-request latency | Little's law; concurrency limits |
| Cost per request | Tokens times prices, by token type | Cost per successful task; daily budget at peak |
| Async pipelines | Queues and workers for work that can wait | At-least-once delivery, dead-letter queues, idempotency |
| Queue-based agents | Long-running agent tasks run by workers from a queue, with state checkpointed | Survive restarts; report progress; cancel |
| Idempotent tools | Calling an operation twice has the same effect as once, usually via an idempotency key | Safe retries for payments, emails, tickets |
| Multi-tenancy | Many customers on shared infrastructure with isolated data, quotas and costs | Noisy neighbours; data isolation in retrieval and caches |
| Context management | Choosing what fits in the context: truncation, summarization, retrieval, compaction | Long conversations; cost grows with context length |
| RAG vs fine-tuning | Knowledge vs behaviour ([topic 5](05-design-patterns.md#choosing-patterns)) | Choosing per requirement |
| Observability | Traces, metrics and alerts per request ([topic 5](05-design-patterns.md#57-llm-observability)) | Debugging a single request; cost and latency dashboards |
| Cost optimization | Caching, routing, batching, shorter prompts and outputs, smaller models | Order of the levers by effort and risk |

## 6.4 Back-of-envelope formulas

Cost per request, with T for tokens and p for the price per million tokens of each token type:

```math
\text{cost} = \frac{T_{\text{in, uncached}}\,p_{\text{in}} + T_{\text{cached}}\,p_{\text{cache read}} + T_{\text{out}}\,p_{\text{out}}}{10^6}
```

Peak load, with a peak factor (peak rate ÷ average rate), and the tokens per minute that peak needs. On the Claude API, only uncached input tokens count toward the input-tokens-per-minute (ITPM) limit:

```math
\text{RPM}_{\text{peak}} = \frac{\text{requests per day}}{1440} \times \text{peak factor}, \qquad \text{ITPM} = \text{RPM}_{\text{peak}} \times T_{\text{in, uncached}}, \qquad \text{OTPM} = \text{RPM}_{\text{peak}} \times T_{\text{out}}
```

Latency of a full reply, from time to first token (TTFT) and time per output token (TPOT), and the number of requests in flight from Little's law (arrival rate λ times time in the system W):

```math
\text{latency} \approx \text{TTFT} + (T_{\text{out}} - 1)\,\text{TPOT}, \qquad L = \lambda W
```

Blended cost when a router sends a share s of traffic to a cheap model, and the availability of a primary plus a fallback whose failures are independent:

```math
c = s\,c_{\text{cheap}} + (1 - s)\,c_{\text{strong}}, \qquad A = 1 - (1 - A_1)(1 - A_2)
```

Two providers at 99.5% each give 99.9975% if their failures are independent. They rarely are fully independent: the same model in the same region shares capacity, so pick a fallback on a different platform or region.

Retry delay with exponential backoff and full jitter (attempt n, base delay b, cap):

```math
\text{delay}_n = \text{uniform}\big(0,\ \min(\text{cap},\ b \cdot 2^n)\big)
```

## 6.5 Reliability: errors, retries, fallbacks

Claude API errors and how a gateway should handle them (from the [errors](https://platform.claude.com/docs/en/api/errors) and [rate limits](https://platform.claude.com/docs/en/api/rate-limits) docs):

| Status | Type | Meaning | Handling |
| --- | --- | --- | --- |
| 400 | `invalid_request_error` | Bad request; also when a spend limit you set is reached | Don't retry; fix the request |
| 429 | `rate_limit_error` | A rate limit, a ramp limit after a sharp increase, or the monthly spend cap | Wait for `retry-after` when present. Tell the causes apart by `error.details.error_code`: `ramp_limit_exceeded` means slow the increase; `enforced_spend_limit_reached` has no `retry-after` and keeps failing until access resumes, so don't retry it |
| 500 | `api_error` | Internal error | Retry with backoff, unless `x-should-retry: false` |
| 504 | `timeout_error` | Request timed out while processing | Retry; use streaming or batches for long requests |
| 529 | `overloaded_error` | The API is temporarily overloaded | Retry with backoff, then fall back |

The Python SDK retries twice by default (three attempts). It follows the `x-should-retry` response header when present; otherwise it retries connection errors, timeouts, 408, 409, 429 and 5xx. It waits for `retry-after` when given, otherwise backs off from 0.5 to 8 seconds. It does not retry an error that arrives inside a stream after the 200 response. If the gateway retries too, set the SDK's `max_retries` deliberately, because retries at two layers multiply.

| Failure | Defence |
| --- | --- |
| Transient errors (429, 5xx, 529) | Retries with exponential backoff and jitter, honoring `retry-after`; a retry budget so retries can't multiply load |
| Provider outage or sustained overload | Circuit breaker per provider; fallback chain to an independent provider or region |
| Slow responses | Per-call timeouts and an overall deadline; stream long outputs |
| Duplicate side effects after a retry | Idempotency keys on requests and tools |
| Traffic spikes | Per-tenant token buckets; queue non-urgent work; ramp traffic up gradually (Claude's ramp limits) |
| Cost spikes | Per-tenant token budgets and spend alerts; `max_tokens` on every call |
| Bad output | Guardrails with retry and fallback ([topic 5](05-design-patterns.md#55-guardrails-and-defensive-ux)) |

## 6.6 Latency and cost levers

| Lever | TTFT | Total latency | Cost | Trade-off |
| --- | --- | --- | --- | --- |
| Stream the response | Same, but visible sooner | Same | Same | Guardrails must handle partial output |
| Prompt caching | Lower | Lower | Lower (reads at 0.1× or less) | Stable prefix first; only helps within the TTL |
| Shorter prompts (fewer examples, retrieve fewer chunks) | Lower | Lower | Lower | May lower quality: check with evals |
| Shorter outputs (`max_tokens`, ask for brevity) | Same | Lower | Lower | Truncation if set too low |
| Smaller model via routing | Lower | Lower | Much lower | Quality on hard queries; needs a router evaluation |
| Lower effort or less thinking | Lower | Lower | Lower | Quality on hard tasks |
| Response cache | Near zero on a hit | Near zero on a hit | Near zero on a hit | Wrong or stale answers |
| Parallel calls (independent steps, tools) | Same | Lower | Same | More concurrent load |
| Batch API | Not interactive | Hours | 50% lower | Only for work that can wait |
| Hedged requests (send a second request if the first is slow) | Lower at p95 | Lower at p95 | Higher | Use only for the slow tail |

## 6.7 Three worked designs

**A. Customer-support assistant, 2 million requests a day.** Numbers from [6.10.1](#6101-capacity-and-cost-estimates).

- Requirements: answers from the help centre and order data; first token under 1 s; escalation to people; personal data protected.
- Estimates: 3,000 input tokens (2,400 of them a stable system prompt and policy text), 300 output tokens. On Claude Sonnet 5.5: $0.0090 per request without caching, $0.0044 with prompt caching, about $8,900 a day. Peak 4,167 requests a minute.
- Rate limits (Build tier, per model): input fits only with prompt caching (2.5M of 5M uncached tokens per minute); output needs 1.25M tokens per minute against a 1M limit. Options: a higher tier, routing part of the traffic to another model (each model has its own limits), or shorter outputs.
- Monthly spend cap (checked 26 Dec 2026): $1,000 at Build and $200,000 at Scale. At $8,880 a day, Build's cap is reached after about 2.7 hours. A 30-day month costs about $266,400, which is over Scale's cap too; with 60% routed to Haiku 5.5 it costs about $115,000 and fits. Check the caps and ask for a higher limit weeks before launch.
- Routing: send easy questions to Claude Haiku 5.5; at 60% routed, cost drops to about $3,800 a day, if evals show quality holds on the routed share.
- Path: gateway (auth, quotas, cache, router) → retrieval over the help centre and order lookup tools → model with streaming → output guardrails (citations, PII) → client. Fallback: the same model on another platform.
- Concurrency: with a 6.6 s full reply, about 460 requests are in flight at peak, which sizes connection pools and worker counts.

**B. Contract-processing pipeline, 500,000 documents a night.**

- No user is waiting, so use a queue and the Batch API (50% cheaper; most batches finish within an hour, results within 24 hours; up to 100,000 requests or 256 MB per batch, whichever comes first).
- Number of batches: with about 4,000 input tokens per contract (roughly 16 KB of text), 256 MB holds about 16,000 contracts. The size limit is reached long before 100,000 requests, so a night needs about 32 batches, not 5.
- Steps: upload → OCR and chunking → extraction with structured outputs → validation (schema, cross-field checks) → low-confidence documents to human review → results to the database.
- Idempotency: each document has an id used as the batch `custom_id` and as the database key, so reprocessing never duplicates records. Results come back in any order; match them by `custom_id`.
- Failures: failed requests go to a retry queue, then to a dead-letter queue for inspection. Track cost per document and extraction accuracy on a labelled sample each night.

**C. Multi-tenant agent platform.**

- Each agent task is a queued job with a checkpointed state ([topic 3](03-ai-agents-memory-and-mcp.md#394-checkpoints-and-human-approval-with-langgraph)), run by workers, so tasks survive restarts and can run for hours.
- Tenancy: per-tenant quotas (requests, tokens, concurrent tasks) enforced by token buckets, separate vector namespaces and cache keys per tenant, per-tenant cost tracking, and credentials scoped to the tenant inside tools.
- Safety: tools are idempotent and permissioned; risky actions need approval; each tenant's data stays in its own context.
- Progress: stream status events to the client; let users cancel; set a step and token budget per task.

## 6.8 Read and watch

| Source | What you get from it |
| --- | --- |
| [Chip Huyen: Building a generative AI platform](https://huyenchip.com/2024/07/25/genai-platform.html) | Gateway, router, caches, guardrails and observability as one architecture |
| [Claude docs: Rate limits](https://platform.claude.com/docs/en/api/rate-limits) | RPM, ITPM and OTPM per model, cache-aware ITPM, ramp limits, response headers |
| [Claude docs: Errors](https://platform.claude.com/docs/en/api/errors) | Status codes, SDK retry behaviour, long requests |
| [Claude docs: Streaming](https://platform.claude.com/docs/en/build-with-claude/streaming) | SSE event types, error events mid-stream, SDK helpers |
| [Claude docs: Batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing) | Batch limits, pricing, results handling |
| [Claude docs: Token counting](https://platform.claude.com/docs/en/build-with-claude/token-counting) and [Context windows](https://platform.claude.com/docs/en/build-with-claude/context-windows) | Budgeting tokens before a call; how context limits work |
| [RouteLLM](https://arxiv.org/abs/2406.18665) ([code](https://github.com/lm-sys/RouteLLM)) | Routers trained on preference data; over 2× cost reduction in some cases without losing quality |
| [FrugalGPT](https://arxiv.org/abs/2305.05176) | Prompt adaptation, LLM approximation and cascades for cost reduction |
| [LiteLLM](https://github.com/BerriAI/litellm) and [Portkey gateway](https://github.com/Portkey-AI/gateway) | Open-source LLM gateways: one API over many providers, fallbacks, budgets |
| [AWS Builders' Library: Timeouts, retries and backoff with jitter](https://builder.aws.com/content/3EumjoZascWd1oZiEgL8ORlv3qE/timeouts-retries-and-backoff-with-jitter) and [Exponential backoff and jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/) | Why jitter, retry budgets, and where to retry |
| [Martin Fowler: Circuit breaker](https://martinfowler.com/bliki/CircuitBreaker.html) | The pattern used in [6.10.2](#6102-a-mini-llm-gateway) |
| [Google SRE book: Handling overload](https://sre.google/sre-book/handling-overload/) and [Addressing cascading failures](https://sre.google/sre-book/addressing-cascading-failures/) | Load shedding, retry amplification, deadlines |
| [Stripe: Designing robust APIs with idempotency](https://stripe.com/blog/idempotency) | Idempotency keys for safe retries |
| [Databricks: LLM inference performance engineering](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices) | TTFT, time per output token, throughput vs latency |
| [MDN: Using server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events) | The SSE protocol used for streaming |
| [System Design Primer](https://github.com/donnemartin/system-design-primer) | General system design: caching, queues, load balancing, estimates |
| [Chip Huyen: AI Engineering (book repo)](https://github.com/chiphuyen/aie-book) | Book on building applications with foundation models; resources and chapter summaries |

Everything below is free to use. Lengths and upload dates come from YouTube; repositories were checked on GitHub (stars, last update, not archived) on 20 Dec 2026.

### Videos

| Video | Length | What it covers |
| --- | --- | --- |
| [ByteByteGo: How ChatGPT works technically](https://www.youtube.com/watch?v=bSvTVREwSNw) (2023) | 8 min | An animated overview of the model behind ChatGPT, how it was trained, and what happens to a prompt. Watch this first. |
| [Exponent (now Aced): Design ChatGPT, system design mock interview](https://www.youtube.com/watch?v=I9-PUPYZyiw) (2023) | 35 min | Functional and non-functional requirements, scale estimates for hundreds of millions of messages a day, and the high-level design ([6.1](#61-how-to-run-a-design-interview)) |
| [sudoCODE: System design of ChatGPT, mock interview with Gaurav Sen](https://www.youtube.com/watch?v=H9Qdm8_JBAs) (2024) | 26 min | A second mock interview of the same question, for comparison |
| [DataInterview: Design a RAG system](https://www.youtube.com/watch?v=Gvqu0YXxlto) (2026) | 11 min | A RAG assistant over Google Cloud docs that cites sources and says "I don't know" ([6.7](#67-three-worked-designs)) |
| [Mark Moyou: Mastering LLM inference optimization](https://www.youtube.com/watch?v=9tvJ_GYJA-o) (AI Engineer, 2025) | 34 min | Sizing a deployment: hardware, quantization, parallelism, KV cache budgets and expected token lengths ([6.4](#64-back-of-envelope-formulas)) |
| [IBM Technology and Red Hat: How the KV cache speeds up LLMs](https://www.youtube.com/watch?v=o0gkdZBtwEg) (2026) | 11 min | KV cache and paged attention across prefill and decode |
| [DataMListic: Continuous batching](https://www.youtube.com/watch?v=X8CwAqYxH1E) (2026) | 4 min | Why decoding one request at a time leaves the GPU idle, and how continuous batching fills it ([6.6](#66-latency-and-cost-levers)) |
| [AI Engineer: Deep dive on LLM inference at scale](https://www.youtube.com/watch?v=y2W4FNAuPEA) (2026) | 1 h 28 min | A workshop that builds KV cache memory figures from first principles, for example why 80 users with 16k-token contexts on Mistral 7B need about 42 GB for the cache alone |
| [Stanford CS336, Spring 2026: Lecture 10, Inference](https://www.youtube.com/watch?v=EfM546A79aM) | 1 h 25 min | The inference lecture from Stanford's language modelling course |
| [The Pragmatic Engineer: AI engineering with Chip Huyen](https://www.youtube.com/watch?v=98o_L3jlixw) (2025) | 1 h 15 min | The author of *AI Engineering* on how teams build applications on foundation models |

### MOOCs (full online courses)

Full courses with a syllabus and a sequence of lectures, from universities and course platforms. The lectures and materials are free unless the row says otherwise. Checked on 20 Dec 2026.

| Course | Format and cost | What it covers |
| --- | --- | --- |
| [Stanford CS 329S: Machine Learning Systems Design](https://stanford-cs329s.github.io/) (Chip Huyen, 2022) | Free lecture notes and slides; the lecture recordings were for enrolled students only. The notes became the book *Designing Machine Learning Systems* | Production ML end to end: requirements, training data, features, evaluation, deployment, failure diagnosis, distribution shift, monitoring and continual learning. The non-LLM half of a design interview |
| [CMU 11-868: Large Language Model Systems, Spring 2026](https://llmsystem.github.io/llmsystem2026spring/) | Free slides and homework on the course site; it is taught in person and the site links no lecture videos | GPU programming, distributed training, efficient serving with systems such as vLLM, SGLang and FlashAttention, and quantization ([6.4](#64-back-of-envelope-formulas)) |
| [MIT 6.5940: TinyML and Efficient Deep Learning Computing, Fall 2024](https://hanlab.mit.edu/courses/2024-fall-65940) | Free: a video and slides for every lecture on the course page, and labs. Taught by Song Han. The course wasn't offered in 2025; a [Fall 2026 offering](https://hanlab.mit.edu/courses/2026-fall-65940), renamed TinyML and Efficient AI Computing, is also online | Pruning, quantization, distillation, efficient LLM deployment and long-context LLMs: the methods behind the latency and cost numbers in a design |
| [Made With ML](https://madewithml.com/) (Goku Mohandas, Anyscale) | Free lessons with code | Design (product and system), data, training, evaluation, serving, testing, CI/CD and monitoring for one ML application |

### Courses, repositories and interactive tools

| Resource | What you get from it |
| --- | --- |
| [kipply: Transformer inference arithmetic](https://kipp.ly/transformer-inference-arithmetic/) | The memory and FLOP arithmetic behind prefill and decode latency, KV cache size and batching ([6.4](#64-back-of-envelope-formulas)) |
| [ray-project/llm-numbers](https://github.com/ray-project/llm-numbers) | "Numbers every LLM developer should know". Its figures date from May 2023 and the repository last changed in August 2023, so check the prices and GPU figures against current ones. |
| [Anyscale: Continuous batching for LLM inference](https://www.anyscale.com/blog/continuous-batching-llm-inference) and [vLLM: PagedAttention](https://vllm.ai/blog/2023-06-20-vllm) | The two posts that explain why modern servers get much higher throughput than static batching |
| [Lilian Weng: Large transformer model inference optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/), [NVIDIA: Mastering LLM techniques, inference optimization](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/), [Hugging Face: Optimizing your LLM in production](https://huggingface.co/blog/optimize-llm) | Three surveys of quantization, attention variants, KV cache handling, batching and parallelism |
| [DeepLearning.AI: Efficiently Serving LLMs](https://www.deeplearning.ai/short-courses/efficiently-serving-llms/) | Short course, free to enrol (the certificate needs a paid plan): KV caching, the latency versus throughput trade-off of batching, and serving many LoRA adapters from one server, in code |
| [stas00/ml-engineering](https://github.com/stas00/ml-engineering) | An open book on the hardware, networking, storage, training and inference side of large models |
| [ByteByteGoHq/system-design-101](https://github.com/ByteByteGoHq/system-design-101) | Diagrams of general system design topics (caching, queues, load balancers, APIs) for the non-LLM half of a design interview |

### Practice questions online

Answer each question out loud before reading the answer, then compare it with [6.9](#69-interview-qa).

| Source | Questions for this topic | Answers |
| --- | --- | --- |
| [Awesome Generative AI Guide: AI system design case studies](https://github.com/aishwaryanr/awesome-generative-ai-guide/tree/main/interview_prep/system-design) | 10 worked designs (coding agent, customer support agent, text-to-SQL, voice support agent, clinical scribe and others), each with a full answer and the follow-up questions | In the repository |
| [AI Engineer Interview Questions: AI system design](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/11-ai-system-design) | 10 case studies: enterprise RAG, code assistant, support agent, semantic search, moderation, document pipeline, text-to-SQL, meeting assistant, voice agent, LLM gateway | In the repository |
| [AI Engineer Interview Questions: inference and production](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/08-inference-and-production) | 62 questions on serving, latency, cost and reliability | In the repository |
| [AI Engineering Interview Questions (Amit Shekhar): AI system design](https://github.com/amitshekhariitbhu/ai-engineering-interview-questions#ai-system-design) and [AI infrastructure and scalability](https://github.com/amitshekhariitbhu/ai-engineering-interview-questions#ai-infrastructure-and-scalability) | 49 and 39 questions | 14 of the 49 and 27 of the 39 link to an answer on the author's blog or YouTube channel; the rest have no answer |
| [LLMInterviewQuestions: deployment of LLMs](https://github.com/llmgenai/LLMInterviewQuestions#deployment-of-llm) and [case studies](https://github.com/llmgenai/LLMInterviewQuestions#case-studies) | Question lists collected from interviews | Questions only; the answers are in a paid course |

## 6.9 Interview Q&A

Answer each question out loud before opening it. For published company examples to support an answer, see [case studies](case-studies.md).

### Process and sizing

<details>
<summary><b>Q1. How do you approach an AI system design interview?</b></summary>

Follow the steps in [6.1](#61-how-to-run-a-design-interview): clarify requirements (users, quality bar, latency target, volume, budget, data sensitivity, costly mistakes), estimate load and cost, draw the request path and the offline path, go deep on the two or three areas that matter most for this product, walk through failure modes and what the user sees in each, and end with evals and monitoring. Say your assumptions out loud and name the trade-off whenever you choose. Interviewers look for numbers, failure handling and a measurement plan, not a list of tools.

</details>

<details>
<summary><b>Q2. Estimate the daily cost of an assistant that handles 2 million requests a day.</b></summary>

Ask for or assume the token profile: say 3,000 input tokens, of which 2,400 are a stable system prompt and documents, and 300 output tokens. On Claude Sonnet 5.5 ($2 input, $0.10 cache read, $10 output per million tokens): without caching, 3,000 × $2 + 300 × $10 = $0.009 per request, $18,000 a day. With prompt caching, 600 × $2 + 2,400 × $0.10 + 300 × $10 = $0.00444, about $8,900 a day. Output tokens are now the largest cost, so shorter answers and routing easy questions to a cheaper model matter most next: 60% on Haiku 5.5 gives about $3,800 a day ([6.10.1](#6101-capacity-and-cost-estimates)). State that prices change and should be checked.

</details>

<details>
<summary><b>Q3. Will that traffic fit within the provider's rate limits? What if it doesn't?</b></summary>

Compute peak per minute: 2M ÷ 1,440 × 3 (peak factor) ≈ 4,167 requests per minute. Input: 12.5M tokens per minute without caching, 2.5M with it; Claude counts only uncached input toward ITPM, so caching turns a 250% overrun into 50% of the Build-tier limit (5M). Output: 1.25M tokens per minute against a 1M limit. Options: request a higher tier; split traffic across models, since each model has its own limits; shorten outputs; move non-urgent work to the Batch API, which has separate limits and no ramp limits; and smooth bursts with a queue. Check the monthly spend cap as well: at about $8,900 a day, this traffic passes the $1,000 Build cap within hours and the $200,000 Scale cap within a month. Also watch ramp limits: a sudden jump in traffic can return 429s below the rate limit, so increase load gradually.

</details>

<details>
<summary><b>Q4. Explain throughput vs latency for LLM serving.</b></summary>

Latency is the time for one request: TTFT plus the time to generate each output token. Throughput is how much work the system completes per second (requests or tokens). Inference servers run many requests together in one batch on a GPU, which raises throughput, but each decode step takes longer as the batch grows, so every request generates more slowly and latency rises. Little's law links them: requests in flight = arrival rate × latency, so at 69 requests a second and 6.6 s per reply about 460 requests are in flight. With a hosted API you control concurrency and output length; with self-hosting (topic 8) you also choose batch sizes and hardware to hit a latency target at the lowest cost.

</details>

### Routing, gateways and tenancy

<details>
<summary><b>Q5. How would you route requests between models?</b></summary>

Options, from simplest: rules (by product feature, tenant tier or input length); a classifier trained on labelled examples of which model was good enough; an LLM call with a small model that rates difficulty; and cascades, where a cheap model answers first and a check (a validator, a confidence score, an LLM judge) escalates to a stronger model when needed (FrugalGPT). RouteLLM trains routers on human preference data. Whatever the method, the labels come from running both models on real queries and grading the answers, and the router is judged by quality and cost together. Route by task where possible: a feature that only classifies or extracts can use a small model with no router at all.

</details>

<details>
<summary><b>Q6. How do you evaluate a router?</b></summary>

Build a labelled set: run the strong and cheap models on real queries and grade both answers, which tells you for each query whether the cheap model was good enough. Then measure, for each router setting, the share of traffic sent to the strong model, how many queries that needed the strong model went to the cheap one, and the cost relative to always using the strong model; plot quality against cost. Compare against simple baselines. In [6.10.4](#6104-evaluating-routing-policies), a keyword rule sent 12 of 16 hard queries to the cheap model, an embedding k-nearest-neighbour router at threshold 0.8 sent 3, and a length rule sent 2, on a small hand-labelled set. On 40 new questions whose length gives no hint, the length rule sent 10 of 20 hard queries to the cheap model and the embedding router (threshold 0.6) sent 1, so test on data that doesn't share the shortcut. Re-check the router when models or traffic change.

</details>

<details>
<summary><b>Q7. What is an LLM gateway, and why use one?</b></summary>

A service between your applications and model providers. It handles authentication and tenant identity, per-tenant rate limits and token budgets, caching, routing, provider credentials, retries, circuit breakers and fallbacks, request and cost logging, and sometimes guardrails. Centralizing these means every application gets the same reliability and cost controls, provider keys live in one place, switching or adding a provider is a configuration change, and usage can be attributed to teams and tenants. The cost is one more hop (a few milliseconds) and a component that must itself be highly available. LiteLLM and Portkey are open-source examples; [6.10.2](#6102-a-mini-llm-gateway) is a minimal one.

</details>

<details>
<summary><b>Q8. Where do caches go in an LLM system?</b></summary>

At the gateway: an exact-match response cache, then possibly a semantic cache with entity checks, keyed by tenant, prompt version and model. In the orchestrator: caches for embeddings, retrieval results and tool calls with TTLs matched to how fast the data changes. At the provider: prompt caching for the stable prefix, which also raises throughput on Claude because cache reads don't count toward the ITPM rate limit. Cache only answers that passed guardrails and don't depend on per-user data, unless the key includes the user. Topic 5 covers the details and the false-hit problem ([5.4](05-design-patterns.md#54-caching)).

</details>

<details>
<summary><b>Q9. How do you design for multiple tenants?</b></summary>

- **Isolation of data:** per-tenant namespaces or filters in the vector store, tenant ids in every cache key, tools that receive the tenant's credentials from the session rather than from the model.
- **Isolation of capacity:** per-tenant token buckets for requests and tokens and limits on concurrent tasks, so one tenant's spike doesn't exhaust shared provider limits (the noisy-neighbour problem). In [6.10.2](#6102-a-mini-llm-gateway) the tenant sending three times its quota gets 429s while the others are served.
- **Cost attribution:** log tokens and cost per tenant; enforce budgets.
- **Configuration:** per-tenant model choices, prompts and data-retention settings.
- **Compliance:** some tenants need data kept in a region or not retained, which limits which providers and features (such as batch storage) you can use for them.

</details>

### Reliability

<details>
<summary><b>Q10. The primary model provider has an outage. What happens in your system?</b></summary>

Calls fail with 5xx or 529 errors. The gateway retries a couple of times with backoff, then the circuit breaker for that provider opens after a run of failures, so later requests skip it immediately instead of waiting on timeouts. Requests go to the next provider in the fallback chain: the same model on another platform or region, then possibly a different model. After a cooldown, the breaker sends one trial request; when it succeeds, traffic returns. In [6.10.2](#6102-a-mini-llm-gateway), a 30-second outage opened the breaker at 42.3 s, 34 requests were served by the fallback, no request failed, and the breaker closed at 76.8 s. Make sure the fallback has enough rate-limit headroom to take the load, test the fallback path regularly, and alert when it is in use.

</details>

<details>
<summary><b>Q11. How should retries work for LLM calls?</b></summary>

Retry only transient errors: 429, 500, 504, 529 and connection failures; never 400-type errors. Use exponential backoff with jitter so that many clients don't retry at the same moment, and wait at least the `retry-after` value when the response gives one. Cap attempts (2 or 3) and keep an overall deadline. Retry at one layer: if the SDK retries twice and the gateway retries twice and the application retries twice, one failure becomes 27 attempts. Use a retry budget (for example, retries may add at most 10% to traffic) so retries can't overload a struggling provider. Make the operation idempotent before retrying anything with side effects.

</details>

<details>
<summary><b>Q12. What does a circuit breaker add on top of retries?</b></summary>

Retries handle short failures in one request. A circuit breaker tracks failures across requests: after a threshold of consecutive failures it opens and requests skip that provider at once, which saves the time each request would spend on failing calls and stops adding load to a provider that is already overloaded. After a cooldown it lets one trial request through (half-open); success closes the breaker, failure opens it again. The cooldown sets how quickly traffic returns after recovery: in [6.10.2](#6102-a-mini-llm-gateway) the outage ended at 70 s but the breaker closed at 76.8 s, the next trial after a 10-second cooldown.

</details>

<details>
<summary><b>Q13. Why do tools and requests need to be idempotent?</b></summary>

Retries, timeouts and at-least-once queues all mean an operation can run twice. If the first call to `issue_refund` succeeded but the response was lost, a retry issues a second refund. Give each logical operation an idempotency key (a request id, a document id, an agent step id) and have the tool store the key with the result; a repeated call with the same key returns the stored result instead of acting again. Payment APIs such as Stripe work this way. For agents, generate the key from the task id and step number so a resumed task doesn't repeat completed actions.

</details>

<details>
<summary><b>Q14. How do you handle timeouts and errors in streamed responses?</b></summary>

Set a connection timeout, a timeout for the first token, an idle timeout between tokens, and an overall deadline. A streamed response returns 200 before generation finishes, so errors (for example an overload) can arrive as an error event in the middle of the stream; the Claude SDK doesn't retry these. Decide what the client sees: keep the partial text and show a retry button, or retry from the start on a fallback and replace the partial output. Log stream failures separately from request failures, since HTTP status alone won't show them.

</details>

### Latency and streaming

<details>
<summary><b>Q15. Which latency metrics matter, and to whom?</b></summary>

TTFT matters in chat, because users see progress once the first token appears. Time per output token sets reading speed; generation faster than people read adds little in chat. End-to-end latency matters when the whole output is needed before anything happens: JSON for another service, tool calls in an agent, a classification. Track p50 and p95, since users notice the slow tail. On models that think before answering, the first text token comes after the thinking, so measure time to first visible text, not first byte.

</details>

<details>
<summary><b>Q16. How do you design streaming from the model to the browser?</b></summary>

The provider streams server-sent events to your backend; your backend streams to the client, usually also as SSE (one-directional, plain HTTP) or over WebSockets when the client also sends messages during generation. The browser's built-in `EventSource` client only sends GET requests, so chat apps that POST a prompt usually read the SSE stream with `fetch` instead. The gateway must pass chunks through without buffering. Output guardrails have to work on partial text: check chunks as they arrive and stop the stream on a violation, or hold back the parts that need checking, such as citations. Send a final event with usage and the finish reason, handle client disconnects by cancelling the upstream request so you stop paying for tokens nobody reads, and send keep-alives through proxies with idle timeouts.

</details>

<details>
<summary><b>Q17. The assistant feels slow. How do you make it faster?</b></summary>

Measure first: which span takes the time ([topic 5](05-design-patterns.md#5103-tracing-a-rag-request-with-opentelemetry)). Then, by typical impact: stream the response; cache the stable prompt prefix (lower TTFT); shorten the prompt (fewer retrieved chunks, fewer examples); shorten the output; route easy requests to a smaller, faster model; lower the effort or thinking setting where quality allows; run independent retrieval and tool calls in parallel; cache whole answers for repeated questions; and send a second request when the first is slow (hedging) to cut p95. Check each change with evals, since several of these trade quality for speed.

</details>

### Batch, queues and long-running work

<details>
<summary><b>Q18. When do you use batch processing instead of real-time calls?</b></summary>

When nobody waits for the answer within seconds: nightly document processing, evals, embedding backfills, classification of a backlog, generating product descriptions. Claude's Batch API charges 50% of standard prices, has its own rate limits, takes up to 100,000 requests or 256 MB per batch, finishes most batches within an hour and returns results within 24 hours. Results come back in any order, so match them by `custom_id`, and handle `errored` and `expired` results by resubmitting. Use real-time calls for interactive features and anything with a deadline shorter than the batch window.

</details>

<details>
<summary><b>Q19. Design an asynchronous LLM pipeline with queues.</b></summary>

Producers put jobs (a document id, a task) on a queue; workers pull jobs, call the model, validate the output and write results. Queues usually deliver at least once, so make processing idempotent: use the job id as the key for results. Retry failed jobs with backoff a fixed number of times, then move them to a dead-letter queue for inspection. Control concurrency per worker pool to stay within provider rate limits. Track queue depth, job age, failure rate and cost per job, and alert when the oldest job is older than the deadline. For large volumes, workers can group jobs into Batch API submissions.

Company example: [Airbnb's test migration](case-studies.md#airbnb-a-test-migration-with-llms) validated every file at each step and retried with the errors.

</details>

<details>
<summary><b>Q20. How do you run agents that take minutes or hours?</b></summary>

Don't hold an HTTP request open. Accept the task, return a task id, and run it on a worker from a queue. Checkpoint the agent's state after every step (LangGraph checkpointers, or a durable-execution engine such as Temporal), so a crashed worker's task resumes on another worker from the last step. Make every tool idempotent, keyed by task id and step. Stream progress events to the client, support cancellation, and enforce budgets on steps, tokens, cost and wall-clock time. Long human approvals are just a pause in the checkpointed state ([topic 3](03-ai-agents-memory-and-mcp.md#394-checkpoints-and-human-approval-with-langgraph)).

</details>

### Context and budgets

<details>
<summary><b>Q21. How do you manage token budgets and context?</b></summary>

Set limits at each level: per request (count input tokens before sending with the token counting endpoint, and set `max_tokens` on every call; on models that think by default, `max_tokens` covers thinking plus text), per user and tenant per day, and per agent task. Fit context to a budget in priority order: system prompt and tools, the user's question, the most relevant retrieved chunks, recent turns verbatim, and a summary of older turns. Compact or summarize long conversations instead of sending the whole history, since cost and latency grow with every input token. Reject or truncate oversized inputs with a clear message ([6.10.2](#6102-a-mini-llm-gateway) rejects them before any call).

</details>

<details>
<summary><b>Q22. In a system design, how do you decide between RAG and fine-tuning?</b></summary>

By requirement: facts that change, are private, or must be cited call for RAG; consistent behaviour, format or tone, or a narrow task at lower cost and latency call for fine-tuning a smaller model. Many systems use both. In an interview, also mention operations: RAG needs an ingestion and indexing pipeline and retrieval evals; fine-tuning needs labelled data, training runs, and re-training when the base model changes. See [topic 5 Q2](05-design-patterns.md#choosing-patterns) and topic 9.

</details>

### Full designs

<details>
<summary><b>Q23. Design a customer-support assistant for 2 million requests a day.</b></summary>

Use [6.7 A](#67-three-worked-designs) as the outline: requirements; estimates (cost about $8,900 a day on Sonnet 5.5 with caching; peak 4,167 requests a minute; output tokens over the Build-tier limit; monthly spend over the Build and Scale caps); architecture (gateway with auth, quotas, cache and router; RAG over the help centre; order tools that take the customer id from the session; streaming; output guardrails; escalation to people); reliability (retries, breaker, fallback to another platform); evals (golden set and CI gate, sampled judges in production, feedback); and cost levers (routing, shorter outputs, caching). End with the risks: prompt injection through order notes, wrong refunds, and how each is limited.

</details>

<details>
<summary><b>Q24. Design a pipeline that extracts fields from 500,000 contracts every night.</b></summary>

Use [6.7 B](#67-three-worked-designs): a queue and the Batch API, structured outputs with a schema per contract type, validation and cross-field checks, human review for low-confidence documents, idempotent writes keyed by document id, retry and dead-letter queues, a labelled sample to measure extraction accuracy each night, and cost per document. Estimate: at 8,000 input and 500 output tokens per contract on Sonnet 5.5 batch prices ($1 and $5 per million), each contract costs about $0.0105, so 500,000 cost about $5,250 a night; a cheaper model for simple contract types lowers it further.

</details>

<details>
<summary><b>Q25. Your LLM costs are three times the budget. What do you do?</b></summary>

Find where the money goes: cost by feature, tenant, model and token type from traces. Then, roughly in order of effort and risk: turn on prompt caching for stable prefixes; cap `max_tokens` and ask for shorter outputs (output tokens cost 5× input); trim prompts (fewer examples, fewer or smaller retrieved chunks, compacted history); move non-urgent work to the Batch API; route easy requests to a smaller model after a router evaluation; cache repeated answers; reduce agent steps; and for a stable high-volume task, fine-tune a small model. Check quality with evals after each change, and add per-tenant budgets and alerts so the overrun is caught early next time.

</details>

### Load testing and forecasting

<details>
<summary><b>Q26. How do you load-test an LLM application before launch?</b></summary>

- **Realistic requests:** replay recorded or synthetic prompts whose input and output lengths follow the real distribution, including the long tail. Load tests built from one short prompt underestimate cost, rate-limit use and latency.
- **Two kinds of test:**
  - Test the gateway and orchestration logic at full scale against a mock provider that returns realistic latencies and injected errors (429, 529, mid-stream errors), as [6.10.2](#6102-a-mini-llm-gateway) does.
  - Test the real API at a smaller scale, to measure TTFT, tokens per second and how close you get to the rate limits.
- **Ramp up gradually.** Claude applies ramp limits, so a test that jumps straight to peak load gets 429s that production traffic, which grows gradually, would not.
- **Measure:** p50 and p95 TTFT and end-to-end latency at each load step, error and 429 rates, uncached input and output tokens per minute against each model's limit, cost per request, and the gateway's own CPU and connection use.
- **Break things on purpose:** kill the primary provider, slow it down, and push one tenant over its quota, and check that the fallback, the breaker and the per-tenant limits behave as designed.

</details>

<details>
<summary><b>Q27. How do you forecast next quarter's LLM spend?</b></summary>

Build it from units, as for any usage-based cost:

```text
spend = requests × (uncached input tokens × input price + cached tokens × cache-read price + output tokens × output price)
```

Model each term separately:
- **Requests:** by feature, from product growth forecasts.
- **Tokens per request:** a distribution, not an average. Agent tasks and long conversations form a heavy tail, so forecast from percentiles or by segment.
- **Cache hit rate and model mix:** both change with routing and prompt changes already planned.
- **Prices:** list prices fall for older models but new models can cost more, so state which models the forecast assumes.

Give a range from scenarios (low, expected, high) rather than one number. Track actual against forecast each week, broken down by the same terms, so a miss can be traced to its cause: more requests, longer outputs, or a lower cache hit rate. Report unit economics alongside the total, such as cost per resolved ticket or per processed document, since total spend rising with usage is expected.

</details>

### Analytics designs

<details>
<summary><b>Q28. Design a text-to-SQL assistant for a company's analysts.</b></summary>

**Requirements to ask about.** Who uses it: analysts who can read SQL, or managers who can't? How many tables are there, and how well are they documented? Do agreed metric definitions exist? The costly mistake is a wrong number that looks right, so assume analysts first and always show the SQL.

**Request path**
1. **Check for a defined metric.** If the question asks for one the company already defines, such as weekly active users, use that definition instead of letting the model write its own.
2. **Narrow the scope.** Pick the business area, then the tables, then the columns. Search only tables this user may read. Let the user correct the chosen tables, and ask a question back when "revenue" or "last week" could mean two things.
3. **Write the SQL** from the reduced schema, metric definitions, join keys and a few reviewed example queries.
4. **Check it in code:** parse it, allow one `SELECT` on approved tables, require a date or partition filter on large tables, and estimate the bytes scanned with a dry run.
5. **Run it** with the user's own permissions, a timeout and a row limit. Send database errors back to the model for at most two repairs.
6. **Check the result.** Zero rows often means an invented filter value, so look up the column's real values. Then show the answer, the SQL, the tables and the assumptions.

This is a fixed workflow. Use an agent loop only if evals show that multi-step questions fail ([topic 3, exercise 3](03-ai-agents-memory-and-mcp.md#exercises)).

**Offline path.** Index table and column descriptions, sample values, metric definitions and reviewed queries. Update them when schemas change, and give each business area an owner.

**Estimate, with assumed volumes.** 2,000 questions a day. Narrowing uses 20,000 input and 600 output tokens on Haiku 5.5 ($0.0023). Writing SQL uses 10,000 input and 1,500 output tokens, including thinking, on Sonnet 5.5 ($0.035). That is about $0.037 a question, or $75 a day before retries and caching. A few full scans of a large table can cost more than that, so limit bytes scanned as well as tokens.

**Evaluation**
- Start with 50 to 100 real questions with reviewed answers. Compare **result sets**, not SQL text, on more than one copy of the data so a wrong query can't match by luck ([topic 9 Q39](09-fine-tuning.md#rl-environments)).
- Score each stage: right area, right tables, valid SQL, correct result. Also run SQL generation with the correct tables supplied, to separate retrieval errors from generation errors.
- Include questions the data can't answer, and score whether it says so.
- In production, track edits to the SQL, repeated questions and thumbs-down, and have an analyst review a weekly sample.

**Security.** Database permissions, SQL checks, and query results treated as untrusted text: see [topic 7 Q27](07-ai-security.md#measuring-defences-and-analytics-agents).

**Rollout.** Start with one team and one well-documented area. Add an area when its own question set passes the threshold you agreed on.

**Trade-offs to name.** Asking the user to confirm tables adds a click and catches an early error. Strict table lists reduce wrong answers and also reduce what can be asked. Defined metrics are reliable, but someone has to maintain them.

Company example: [Uber's QueryGPT](case-studies.md#uber-querygpt-text-to-sql) narrows the domain, tables and columns before writing SQL, and scores the stages separately.

</details>

## 6.10 Code

All scripts are in [`code/06_system_design/`](code/06_system_design/) and were run on 13 Dec 2026, then re-run on 20 Dec 2026 with the same output; output is shown under each. None needs an API key. 6.10.2 uses fake providers and simulated time. 6.10.5 and 6.10.6 call the real API and were not run.

### 6.10.1 Capacity and cost estimates

File: [`capacity.py`](code/06_system_design/capacity.py)

```python
def cost_per_request(w: Workload, model: str, cache: bool = True, batch: bool = False) -> float:
    p = PRICES[model]
    cached = w.cached_tokens if cache else 0
    usd = ((w.input_tokens - cached) * p["input"] + cached * p["cache_read"]
           + w.output_tokens * p["output"]) / 1e6
    return usd * (0.5 if batch else 1.0)          # Message Batches API: 50% of standard prices


def peak_per_minute(w: Workload) -> dict:
    rpm = w.requests_per_day / 1440 * w.peak_factor
    return {"rpm": rpm,
            "itpm_uncached": rpm * (w.input_tokens - w.cached_tokens),
            "itpm_no_cache": rpm * w.input_tokens,
            "otpm": rpm * w.output_tokens}


def latency_s(ttft_s: float, output_tokens: int, tokens_per_s: float) -> float:
    """End-to-end time for a non-streamed reply: first token, then one token per decode step."""
    return ttft_s + (output_tokens - 1) / tokens_per_s
```

```text
Workload: 2M requests/day, peak 3x average, 3,000 input tokens (2,400 cacheable), 300 output
1) Cost
  Sonnet 5.5, no caching             $0.00900/request  $   18,000/day
  Sonnet 5.5, prompt caching         $0.00444/request  $    8,880/day
  Haiku 5.5, prompt caching          $0.00023/request  $      468/day
  Sonnet 5.5, caching + Batch API    $0.00222/request  $    4,440/day
  route 40% to Haiku, rest to Sonnet $0.00276/request  $    5,515/day
  route 60% to Haiku, rest to Sonnet $0.00192/request  $    3,833/day
  route 80% to Haiku, rest to Sonnet $0.00108/request  $    2,150/day
2) Peak traffic vs Build-tier limits for one model
  requests/min                     need        4,167  limit     10,000  fits (42%)
  input tokens/min, no caching     need   12,500,000  limit  5,000,000  OVER (250%)
  input tokens/min, with caching   need    2,500,000  limit  5,000,000  fits (50%)
  output tokens/min                need    1,250,000  limit  1,000,000  OVER (125%)
3) Latency and concurrency (assumed TTFT 0.6 s, 50 output tokens/s)
  time to first token 0.60 s; full reply 6.58 s
  peak arrival rate 69.4 requests/s -> 457 requests in flight (Little's law: L = arrival rate x time in system)
```

Prompt caching halves the cost and is also what makes input fit within the rate limit (2.5M instead of 12.5M uncached tokens per minute). With caching, output tokens are the biggest cost ($0.003 of $0.00444) and the binding rate limit (125% of the Build-tier OTPM). The 6.58 s full reply is why the response must be streamed.

### 6.10.2 A mini LLM gateway

File: [`gateway.py`](code/06_system_design/gateway.py). The rate limiter and circuit breaker:

```python
class TokenBucket:
    """Holds up to `capacity` tokens and refills at `rate` per second. A request takes one token."""
    def __init__(self, rate: float, capacity: float):
        self.rate, self.capacity = rate, capacity
        self.tokens, self.last = capacity, 0.0

    def try_acquire(self, now: float, n: float = 1.0) -> bool:
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
        self.last = now
        if self.tokens >= n:
            self.tokens -= n
            return True
        return False


class CircuitBreaker:
    """closed: calls pass. After `threshold` failures in a row: open, calls are skipped.
    After `cooldown_s`: half-open, one trial call; success closes it, failure opens it again."""
    def __init__(self, threshold: int = 5, cooldown_s: float = 10.0):
        self.threshold, self.cooldown = threshold, cooldown_s
        self.failures, self.opened_at, self.state = 0, 0.0, "closed"
        self.trial_in_flight = False
        self.events: list[tuple[float, str]] = []

    def _set(self, state: str, now: float) -> None:
        if state != self.state:
            self.state = state
            self.events.append((round(now, 1), state))

    def allow(self, now: float) -> bool:
        if self.state == "open" and now - self.opened_at >= self.cooldown:
            self._set("half_open", now)
        if self.state == "half_open":
            if self.trial_in_flight:
                return False                      # only one trial call at a time
            self.trial_in_flight = True
        return self.state != "open"

    def record(self, ok: bool, now: float) -> None:
        self.trial_in_flight = False
        if ok:
            self.failures = 0
            self._set("closed", now)
            return
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.threshold:
            self.opened_at = now
            self._set("open", now)
```

Backoff and the request path:

```python
def backoff_s(attempt: int, rng: random.Random, retry_after: float | None, base: float = 0.5,
              cap: float = 8.0) -> float:
    """Full jitter: a random wait between 0 and base * 2^attempt, capped; never less than retry-after."""
    delay = rng.uniform(0, min(cap, base * 2 ** attempt))
    return max(delay, retry_after or 0.0)


class Gateway:
    def __init__(self, providers, chains, tenant_limits, rng, max_input_tokens=8000, max_retries=2,
                 deadline_s=20.0):
        self.providers, self.chains, self.rng = providers, chains, rng
        self.breakers = {name: CircuitBreaker() for name in providers}
        self.buckets = {t: TokenBucket(rate, burst) for t, (rate, burst) in tenant_limits.items()}
        self.max_input_tokens, self.max_retries, self.deadline_s = max_input_tokens, max_retries, deadline_s
        self.cache: dict[str, str] = {}
        self.stats, self.served_by = Counter(), Counter()
        self.latency: list[tuple[float, float]] = []                   # (arrival time, seconds)
        self.cost = defaultdict(float)

    @staticmethod
    def route(prompt: str) -> str:
        hard = len(prompt) > 300 or re.search(r"\b(why|compare|dispute|contract|explain)\b", prompt.lower())
        return "strong" if hard else "cheap"

    def handle(self, tenant: str, prompt: str, now: float) -> str:
        if len(prompt) // 4 > self.max_input_tokens:                  # rough estimate: 4 characters per token
            return self._count("rejected: over token budget")
        if not self.buckets[tenant].try_acquire(now):
            return self._count("rejected: tenant rate limit (429)")
        route = self.route(prompt)
        key = hashlib.sha256(f"{tenant}|{route}|{' '.join(prompt.lower().split())}".encode()).hexdigest()
        if key in self.cache:
            self.latency.append((now, 0.005))
            return self._count("served from cache")
        elapsed = 0.0
        for i, name in enumerate(self.chains[route]):
            if elapsed > self.deadline_s:                         # checked before taking a breaker's trial slot
                return self._count("failed: deadline exceeded")
            if not self.breakers[name].allow(now + elapsed):
                self.stats["skipped provider: breaker open"] += 1
                continue
            for attempt in range(self.max_retries + 1):
                try:
                    text, lat, tin, tout = self.providers[name].call(prompt, now + elapsed)
                except ProviderError as e:
                    elapsed += e.latency
                    self.breakers[name].record(False, now + elapsed)
                    self.stats[f"provider error {e.status}"] += 1
                    if not e.retryable or attempt == self.max_retries or not self.breakers[name].allow(now + elapsed):
                        break                                         # give up on this provider
                    self.stats["retries"] += 1
                    elapsed += backoff_s(attempt, self.rng, e.retry_after)
                    if elapsed > self.deadline_s:
                        break                                         # out of time: the next loop step reports it
                    continue
                elapsed += lat
                self.breakers[name].record(True, now + elapsed)
                p_in, p_out = PRICE[name.split("/")[0]]
                self.cost[tenant] += (tin * p_in + tout * p_out) / 1e6
                self.cache[key] = text
                self.served_by[name] += 1
                self.latency.append((now, elapsed))
                return self._count("served by fallback provider" if i else "served by first-choice provider")
        if elapsed > self.deadline_s:
            return self._count("failed: deadline exceeded")
        return self._count("failed: no provider available")

    def _count(self, outcome: str) -> str:
        self.stats[outcome] += 1
        return outcome
```

The simulation: three tenants for 120 simulated seconds. `initech` sends 1.5 requests a second against a 0.5 limit. `sonnet/api` returns 529 from 40 s to 70 s, and every provider fails 2% of calls at random.

```text
693 requests from 3 tenants over 120 s; sonnet/api returns 529 from t=40 s to t=70 s
Outcomes:
  served by first-choice provider      392
  served from cache                    138
  rejected: tenant rate limit (429)    125
  served by fallback provider          34
  skipped provider: breaker open       30
  retries                              13
  provider error 529                   11
  provider error 429                   4
  rejected: over token budget          4
  provider error 500                   2
Served by: {'haiku/api': 324, 'sonnet/api': 68, 'sonnet/bedrock': 34}
Circuit breaker on sonnet/api: [(42.3, 'open'), (53.3, 'half_open'), (53.6, 'open'), (64.5, 'half_open'), (64.8, 'open'), (75.7, 'half_open'), (76.8, 'closed')]
Latency of answered requests: p50 0.39 s, p95 1.57 s; during the outage p95 2.06 s
Cost by tenant: {'acme': 0.2568, 'initech': 0.0563, 'globex': 0.1039}
```

What happened: the breaker on `sonnet/api` opened at 42.3 s after five failures in a row. Its half-open trials at 53.3 s and 64.5 s failed, and the trial at 75.7 s succeeded. During the outage, 34 hard requests went to `sonnet/bedrock`, and 30 times a request skipped the open provider without waiting. No request failed. The p95 latency during the outage rose to 2.06 s, against 1.57 s overall. Rate limiting rejected 125 requests: 120 from `initech`, which sent three times its quota, and 5 from short bursts by the other two. 138 repeated prompts came from the cache. The router here is a keyword rule to keep the example short; [6.10.4](#6104-evaluating-routing-policies) shows it routes poorly.

### 6.10.3 Tests for the gateway

File: [`test_gateway.py`](code/06_system_design/test_gateway.py)

```python
def test_circuit_breaker_opens_half_opens_and_closes():
    cb = CircuitBreaker(threshold=3, cooldown_s=10)
    for t in (1, 2, 3):
        cb.record(False, t)
    assert cb.state == "open" and not cb.allow(5)
    assert cb.allow(13) and cb.state == "half_open"          # cooldown over: one trial call
    assert not cb.allow(13.1)                                # a second caller waits for the trial
    cb.record(False, 13.5)
    assert cb.state == "open"                                # trial failed: open again
    assert cb.allow(24)
    cb.record(True, 24.5)
    assert cb.state == "closed"

def test_falls_back_after_retries_on_overload():
    primary = AlwaysFails("sonnet/api", 529)
    gw = make_gateway(primary)
    assert gw.handle("t1", "explain my bill", now=0.0) == "served by fallback provider"
    assert primary.calls == 3                                 # first try + 2 retries


def test_does_not_retry_bad_request():
    primary = AlwaysFails("sonnet/api", 400)
    gw = make_gateway(primary)
    gw.handle("t1", "explain my bill", now=0.0)
    assert primary.calls == 1


def test_cache_is_scoped_per_tenant():
    gw = make_gateway(FakeProvider("sonnet/api", 1.0, 0.0, random.Random(2)))
    assert gw.handle("t1", "explain my bill", 0.0).startswith("served by")
    assert gw.handle("t1", "Explain  my bill", 1.0) == "served from cache"   # normalized
    assert gw.handle("t2", "explain my bill", 2.0) != "served from cache"    # other tenant
```

```text
$ pytest -q test_gateway.py
..........                                                               [100%]
10 passed in 0.08s
```

The tests pin down behaviour the simulation only shows on average: the bucket allows a burst of 3 and then refills one token per second; the breaker goes from open to half-open after the cooldown and back to open when the trial fails; an overloaded primary is tried three times before the fallback; a 400 is not retried; and cache entries don't leak across tenants.

### 6.10.4 Evaluating routing policies

File: [`router_eval.py`](code/06_system_design/router_eval.py)

```python
def keyword_rule(q: str) -> bool:
    return len(q) > 300 or bool(re.search(r"\b(why|compare|dispute|contract|explain)\b", q.lower()))


def knn_scores(k: int = 5) -> np.ndarray:
    """Share of the k most similar labelled queries (excluding the query itself) that needed the strong model."""
    vecs = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").encode(QUERIES, normalize_embeddings=True)
    sims = vecs @ vecs.T
    np.fill_diagonal(sims, -1)                       # leave one out
    neighbours = np.argsort(-sims, axis=1)[:, :k]
    return NEEDS_STRONG[neighbours].mean(axis=1)


def report(name: str, to_strong: np.ndarray) -> None:
    missed = int((NEEDS_STRONG & ~to_strong).sum())          # hard queries answered by the cheap model
    wasted = int((~NEEDS_STRONG & to_strong).sum())          # easy queries sent to the strong model
    adequate = 1 - missed / len(QUERIES)
    cost = (to_strong.sum() + CHEAP_COST * (~to_strong).sum()) / len(QUERIES)
    print(f"  {name:<28} to strong {to_strong.mean():5.0%}   hard sent to cheap {missed:>2}/16   "
          f"easy sent to strong {wasted:>2}/16   adequate {adequate:5.0%}   cost {cost:5.0%}")
```

```text
Policy                         (cost relative to sending everything to the strong model)
  always cheap                 to strong    0%   hard sent to cheap 16/16   easy sent to strong  0/16   adequate   50%   cost    5%
  always strong                to strong  100%   hard sent to cheap  0/16   easy sent to strong 16/16   adequate  100%   cost  100%
  keyword rule                 to strong   19%   hard sent to cheap 12/16   easy sent to strong  2/16   adequate   62%   cost   23%
  length rule (> 55 chars)     to strong   44%   hard sent to cheap  2/16   easy sent to strong  0/16   adequate   94%   cost   47%
  kNN router, threshold 0.2    to strong   94%   hard sent to cheap  0/16   easy sent to strong 14/16   adequate  100%   cost   94%
  kNN router, threshold 0.4    to strong   84%   hard sent to cheap  1/16   easy sent to strong 12/16   adequate   97%   cost   85%
  kNN router, threshold 0.6    to strong   59%   hard sent to cheap  3/16   easy sent to strong  6/16   adequate   91%   cost   61%
  kNN router, threshold 0.8    to strong   50%   hard sent to cheap  3/16   easy sent to strong  3/16   adequate   91%   cost   52%
Keyword rule mistakes:
  sent to strong, easy: explain what the tracking status in transit means
  sent to strong, easy: why can't I log in
  sent to cheap, hard: I was charged twice and one refund failed, what happened and what will you do
  sent to cheap, hard: my order arrived damaged after the 30 day window, am I still covered under warranty
  sent to cheap, hard: write a formal complaint summarizing my three failed deliveries
  sent to cheap, hard: which plan is cheaper for a team of 40 with 10 part-time users
  sent to cheap, hard: the invoice total does not match the sum of the line items, find the mistake
  sent to cheap, hard: I paid for a gift card in euros, how will a refund in dollars be calculated
  sent to cheap, hard: my business account was suspended, list the steps to appeal and the documents I need
  sent to cheap, hard: draft a reply to a customer who is threatening legal action over a late refund
  sent to cheap, hard: translate your return policy into Spanish and keep the legal terms exact
  sent to cheap, hard: summarize this 20 message conversation and tell me what was promised
  sent to cheap, hard: calculate the prorated refund if I cancel the annual plan after 4 months
  sent to cheap, hard: split delivery across three addresses for two orders with different dates
```

The keyword rule from the gateway sends 12 of the 16 hard queries to the cheap model: hard queries rarely contain "why" or "compare". The embedding router, trained on 31 labelled neighbours each time, works better but still makes 6 mistakes at threshold 0.8, because sentence embeddings group queries by topic (refunds, orders) more than by difficulty. The length rule does best here because the hard queries in this hand-written set are longer.

The order reverses when length gives no hint. A second test uses 40 new hand-written questions, with short and long ones among both the easy and the hard (`router` in [`system_figures.py`](videos/06_system_design/system_figures.py); run on 26 Dec 2026). The embedding router uses the 32 questions above as its labelled neighbours:

| Policy | Right, 32 questions above | Right, 40 new questions |
| --- | --- | --- |
| Length rule (> 55 chars) | 30 | 20 |
| kNN router, threshold 0.6 | 23 | 37 |

Both sets are small, so the exact numbers don't carry over to real traffic. The general lessons are to compare any router against simple baselines, to check whether the test set contains a shortcut such as length, and to label real traffic by grading both models' answers; RouteLLM trains routers on thousands of preference labels.

### 6.10.5 Measuring time to first token with streaming

Not run (needs an API key).

```python
import time
from anthropic import Anthropic

client = Anthropic()


def stream_with_timing(question: str, model: str = "claude-sonnet-5-5"):
    start = time.perf_counter()
    first = None
    with client.messages.stream(model=model, max_tokens=4096,
                                messages=[{"role": "user", "content": question}]) as stream:
        for text in stream.text_stream:          # text deltas only; thinking happens before the first one
            if first is None:
                first = time.perf_counter() - start
            print(text, end="", flush=True)
        final = stream.get_final_message()
    total = time.perf_counter() - start
    out = final.usage.output_tokens
    print(f"\nTTFT {first:.2f} s, total {total:.2f} s, {out} output tokens "
          f"({out / (total - first):.0f} tokens/s after the first)")
```

### 6.10.6 Submitting work to the Batch API

Not run (needs an API key). Based on the [batch processing docs](https://platform.claude.com/docs/en/build-with-claude/batch-processing).

```python
import time
from anthropic import Anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

client = Anthropic()
docs = {"contract-0001": "...", "contract-0002": "..."}          # document id -> text

batch = client.messages.batches.create(requests=[
    Request(custom_id=doc_id,                                    # used to match results, which arrive in any order
            params=MessageCreateParamsNonStreaming(
                model="claude-sonnet-5-5", max_tokens=2048,
                messages=[{"role": "user", "content": f"Extract the parties, dates and amounts:\n\n{text}"}]))
    for doc_id, text in docs.items()
])

while client.messages.batches.retrieve(batch.id).processing_status != "ended":
    time.sleep(60)

for result in client.messages.batches.results(batch.id):
    if result.result.type == "succeeded":
        msg = result.result.message
        text = next(b.text for b in msg.content if b.type == "text")
        print(result.custom_id, text[:80])
    else:                                                        # errored, canceled or expired: resubmit later
        print(result.custom_id, result.result.type)
```

## 6.11 Build project

**A mini LLM gateway as an HTTP service**

1. Wrap [`gateway.py`](code/06_system_design/gateway.py) in a FastAPI app with a `POST /v1/chat` endpoint that takes a tenant API key and a prompt.
2. Replace the fake providers with two real ones: Claude Sonnet 5.5 and Claude Haiku 5.5 on the Claude API, with the same model on a second platform as the fallback (or a mock that fails on demand).
3. Stream responses to the client over SSE, with first-token and idle timeouts.
4. Store rate-limit buckets and the cache in Redis so several gateway instances share them.
5. Add OpenTelemetry spans and per-tenant cost logging ([topic 5](05-design-patterns.md#5103-tracing-a-rag-request-with-opentelemetry)).
6. Train the router on 200 of your own queries labelled by grading both models' answers, and report quality and cost against the keyword and length baselines.

Done when: killing the primary provider mid-test causes no failed requests, a tenant over its quota gets 429s without slowing other tenants, and the router evaluation shows lower cost than always using the strong model with no more than 5% of hard queries sent to the cheap model.

## Teaching notes

For a lead teaching this topic to analysts and data scientists who know Python, SQL and statistics but are new to LLM systems and backend services.

### Before you start

- **From topic 1:** tokens, prices and time to first token. **From topic 4:** evaluation, which the router needs (Q6). **From topic 5:** caching and tracing.
- **What they already know maps directly:**
  - capacity planning is forecasting with a peak factor;
  - Little's law (L = λW) comes from queueing theory;
  - the availability of two providers, 1 − (1 − A₁)(1 − A₂), is the probability that two independent events both happen;
  - a router is a classifier with unequal error costs.
- **Backend terms to explain the first time they appear:**
  - an HTTP status code (429: too many requests; 5xx: the server failed);
  - a retry and backoff;
  - a queue and a worker;
  - server-sent events (SSE), a one-way stream from server to browser;
  - idempotency ([topic 3 teaching notes](03-ai-agents-memory-and-mcp.md#the-hardest-idea-explained)).

### Common misconceptions

| Belief | What is true | Where |
| --- | --- | --- |
| More retries make a system more reliable | Retries at three layers turn one failure into 27 calls, made exactly when the provider is overloaded. Retry at one layer, with a budget | Q11 |
| Two providers at 99.5% give 99.9975% availability | Only if their failures are independent. The same model in the same region shares capacity | [6.4](#64-back-of-envelope-formulas) |
| Average traffic is enough for capacity planning | Peak traffic decides it, and the binding limit is often output tokens per minute, not requests | [6.10.1](#6101-capacity-and-cost-estimates) |
| Streaming makes responses faster | Total time is the same. The first words appear sooner, which is what users notice in chat | Q15 |
| A model-based router beats a simple rule | It depends on the data. In 6.10.4 the length rule wins on the first 32 questions (30 right against 23), where hard questions are longer, and loses on 40 questions where length gives no hint (20 against 37). Compare with simple baselines, on data without such shortcuts | [6.10.4](#6104-evaluating-routing-policies) |
| Rate limits are a monthly quota | They are per-minute token buckets per model, with ramp limits on sudden increases | [6.5](#65-reliability-errors-retries-fallbacks), Q3 |
| A generated SQL query that runs is correct | It can join or filter wrongly and still return rows. Compare result sets with reviewed answers | Q28 |

### The hardest idea, explained

**Retry storms: how retries turn a short failure into a long one.** Analysts rarely meet this, because a failed query is simply run again. In a service with many clients, retries are extra load, and it arrives at the worst moment.

A teaching analogy: a phone line goes down for a minute, and everyone redials the moment they hear the busy tone. When the line comes back, all of them call at once and it goes down again.

Three mechanisms make it worse, and three defences address them:

1. **Retries multiply across layers.** The SDK retries 3 times, the gateway retries 3 times, the application retries 3 times: one user action becomes 3 × 3 × 3 = 27 calls. Defence: retry at one layer and set `max_retries` at the others deliberately (Q11).
2. **Clients retry in sync.** Simulate 1,000 clients that all fail at the same moment and retry 3 times. With a fixed backoff (0.5 s, 1 s, 2 s), every retry wave arrives together, and the busiest 100 ms window holds 1,000 requests. With full jitter (a random wait between 0 and the backoff), the busiest window holds 322. The 3,000 retries are the same; their timing differs. Defence: jitter.
3. **Clients keep calling a provider that is down.** Each failing call costs a timeout and adds load. Defence: a circuit breaker, which stops calls after repeated failures and lets one trial through after a cooldown.

Simulation run with NumPy (seed 0) on 20 Dec 2026. The lesson for system design: before adding a retry, ask what happens when every client does it at the same moment.

### Exercises

**1. By hand: size an internal analytics assistant.** 200,000 requests a day, peak 4 times the average, 8,000 input tokens per request (6,000 of them a cached schema and instructions), 600 output tokens, on Claude Sonnet 5.5 at Build-tier limits (10,000 RPM, 5M uncached input and 1M output tokens per minute). Compute peak requests per minute, the token rates against the limits, cost per day with caching, and requests in flight at peak with a 1 s TTFT and 50 tokens per second.

<details>
<summary>Answer</summary>

- Peak RPM = 200,000 ÷ 1,440 × 4 = **556**, 6% of the RPM limit.
- Uncached input: 556 × 2,000 = **1.11M tokens per minute**, 22% of the limit; without caching it would be 4.44M (89%).
- Output: 556 × 600 = **333k tokens per minute**, 33% of the limit.
- Cost per request = (2,000 × $2 + 6,000 × $0.10 + 600 × $10) ÷ 10⁶ = **$0.0106**, about **$2,120 a day** (without caching, $4,400).
- Full reply = 1 + 599 ÷ 50 = 12.98 s. Arrival rate 556 ÷ 60 = 9.26 per second, so L = 9.26 × 12.98 ≈ **120 requests in flight**.

It fits with room to spare. Output is 57% of the cost, so long answers are the first thing to check. Computed with the functions in [`capacity.py`](code/06_system_design/capacity.py) on 20 Dec 2026.

</details>

**2. Change a script: tune the circuit breaker's cooldown.** In [`gateway.py`](code/06_system_design/gateway.py), `CircuitBreaker` waits 10 s before a trial call. Change `cooldown_s` to 3.0, then to 30.0. The outage lasts from 40 s to 70 s. Before running, predict when the breaker closes and how many trial calls fail in each case.

<details>
<summary>Answer</summary>

Run on 20 Dec 2026 (the 10 s line is from [6.10.2](#6102-a-mini-llm-gateway)):

```text
cooldown 3 s:  opened 42.3, 6 failed trials, closed at 72.3 s; fallback served 31
cooldown 10 s: opened 42.3, 2 failed trials, closed at 76.8 s; fallback served 34
cooldown 30 s: opened 42.3, 0 failed trials, closed at 74.0 s; fallback served 32
```

Most people predict that the shortest cooldown recovers fastest and the longest recovers slowest. The 30 s cooldown closed before the 10 s one, because its single trial happened to fall just after the outage ended (72.6 s), while the 10 s breaker's trial at 64.8 s failed and it then waited until 75.7 s.

That order comes from this one outage length. Over 200 random outages of 15 to 75 s (`breaker` in [`system_figures.py`](videos/06_system_design/system_figures.py); run on 26 Dec 2026), the usual prediction holds on average:

| Cooldown | Closed after the outage ended (mean) | Failed trials (mean) |
| --- | --- | --- |
| 3 s | 3.8 s | 9.9 |
| 10 s | 7.8 s | 3.5 |
| 30 s | 17.6 s | 1.0 |

One of the 200 runs with a 30 s cooldown had not closed when the simulation ended and is left out of its mean closing time. A short cooldown sends more trial calls to a provider that is down; each one costs a failed request's latency and adds load. A long cooldown can leave traffic on the fallback for up to one cooldown after recovery. Choose it from the cost of each: how much load a struggling provider can take, against how much the fallback costs or how much worse it is.

</details>

**3. Design: classify 3 million support tickets every night for a dashboard.** The BI team wants each ticket tagged with a topic and a sentiment for a daily dashboard. Tickets average 500 input tokens, and the answer is about 20 tokens of JSON. Design the pipeline.

<details>
<summary>Answer</summary>

- **Batch, not real-time.** The dashboard updates daily, so use the Batch API at half price.
- **Model and cost:**
  - Claude Haiku 5.5 at batch prices ($0.05 and $0.25 per million): 3M × (500 × $0.05 + 20 × $0.25) ÷ 10⁶ ≈ **$90 a night**.
  - The same on Sonnet 5.5: about **$1,800**.
  - Start with Haiku, and move to Sonnet only for categories where the eval shows it falls short.
- **Limits:**
  - A batch holds at most 100,000 requests, so this is 30 batches.
  - At Build tier at most 300,000 batch requests can wait in the processing queue at once, so submit in waves of 3 batches.
  - Leave time within the 24-hour window.
- **Idempotency:** the ticket id is the `custom_id` and the primary key of the results table. Reprocessing overwrites rather than duplicates, and results are matched by id, not by order.
- **Output:** structured output with enums for topic and sentiment. Store the model id and prompt version with each row, so a change in the dashboard can be traced to a change in the classifier.
- **Quality:**
  - a labelled set of 500 tickets with per-class precision and recall before launch;
  - a nightly sample of 100 checked by a person;
  - alerts when category shares shift sharply.
- **Failures:** resubmit `errored` and `expired` results the next night. Tickets left untagged appear as "pending", not as missing data.

</details>

### How to check understanding

Ask these in a 1:1. A good answer includes the points listed.

1. **"In 6.10.2 the outage ended at 70 s. Why did the breaker close at 76.8 s?"** After opening, it only tries the provider again after the cooldown. Its trial at 64.8 s failed, so the next one came at 75.7 s and succeeded. Recovery is detected at the next trial, not when the provider recovers.
2. **"The SDK, the gateway and the application each retry 3 times. What happens during an overload?"** One request can become 27 calls, all arriving while the provider is already overloaded, which prolongs the overload. Retry at one layer with backoff, jitter and a budget, and add a circuit breaker.
3. **"Average traffic is 1,400 requests a minute against a 10,000 RPM limit, so we're fine. What's missing?"**
   - Peak traffic, not the average.
   - The input and output token limits per minute, which often bind before requests do.
   - The token distribution's tail.
   - Ramp limits when traffic jumps.
   - That each model has its own limits.

---

[← Back to contents](README.md) · Previous: [← 5. Seven design patterns](05-design-patterns.md) · Next: [7. AI security →](07-ai-security.md)
