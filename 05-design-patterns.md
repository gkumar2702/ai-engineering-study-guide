# 5. Seven AI engineering design patterns

These seven patterns come up again and again in LLM products: RAG, fine-tuning, caching, guardrails with defensive UX, user feedback, agentic evals and LLM observability. The list follows Eugene Yan's [Patterns for building LLM-based systems and products](https://eugeneyan.com/writing/llm-patterns/), with agentic evals and observability added. Interviewers ask which pattern solves which problem, what each costs, and how they fit together in one request path. RAG, evals and fine-tuning have their own topics; this one covers all seven briefly and goes deeper into caching, guardrails and defensive UX, feedback loops and observability.

**[Study guide for this topic](study-guides/05-design-patterns.md)** · [← Back to contents](README.md) · Previous: [← 4. Evals](04-evals.md) · Next: [6. AI system design →](06-ai-system-design.md)

## Contents

- [5.1 The seven patterns at a glance](#51-the-seven-patterns-at-a-glance)
- [5.2 Which pattern for which problem](#52-which-pattern-for-which-problem)
- [5.3 Key concepts](#53-key-concepts)
- [5.4 Caching](#54-caching)
- [5.5 Guardrails and defensive UX](#55-guardrails-and-defensive-ux)
- [5.6 User feedback](#56-user-feedback)
- [5.7 LLM observability](#57-llm-observability)
- [5.8 Read and watch](#58-read-and-watch)
  - [Videos](#videos)
  - [MOOCs (full online courses)](#moocs-full-online-courses)
  - [Courses, repositories and interactive tools](#courses-repositories-and-interactive-tools)
  - [Practice questions online](#practice-questions-online)
- [5.9 Interview Q&A](#59-interview-qa)
  - [Choosing patterns](#choosing-patterns) (Q1–Q3)
  - [Caching](#caching) (Q4–Q8)
  - [Guardrails and defensive UX](#guardrails-and-defensive-ux) (Q9–Q14)
  - [User feedback](#user-feedback) (Q15–Q17)
  - [Observability](#observability) (Q18–Q22)
  - [Agentic evals and fine-tuning](#agentic-evals-and-fine-tuning) (Q23–Q24)
  - [Cost analysis and drift](#cost-analysis-and-drift) (Q25–Q27)
- [5.10 Code](#510-code)
- [5.11 Build project](#511-build-project)
- [Teaching notes](#teaching-notes)

---

## 5.1 The seven patterns at a glance

```mermaid
flowchart LR
    U[User] --> UX[Defensive UX:<br/>expectations, edit, undo]
    UX --> IG[Input guardrails:<br/>PII, injection, scope]
    IG --> C{Cache hit?}
    C -->|yes, already checked| UX2
    C -->|no| R[RAG:<br/>retrieve context]
    R --> L[LLM call<br/>base or fine-tuned model]
    L --> OG[Output guardrails:<br/>schema, grounding, safety]
    OG --> UX2[Response with citations<br/>and feedback controls]
    UX2 --> F[User feedback:<br/>thumbs, edits, escalations]
    F --> D[Datasets:<br/>eval cases, preference pairs]
    D --> E[Evals, including agentic evals]
    D --> FT[Fine-tuning]
    O[Observability: one trace per request,<br/>a span for every step above] -.-> C
    O -.-> R
    O -.-> L
    O -.-> OG
```

| Pattern | Problem it solves | How it works | Main cost or risk | Covered in |
| --- | --- | --- | --- | --- |
| RAG | The model lacks recent, private or citable knowledge | Retrieve relevant chunks and put them in the prompt | Retrieval quality limits answer quality; extra latency | [Topic 2](02-rag-and-retrieval-metrics.md) |
| Fine-tuning | Prompting can't reach the format, style, domain behaviour or cost target | Train the weights on examples (SFT) or preferences (DPO), often with LoRA | Data collection, training cost, retraining when the base model changes | Topic 9 |
| Caching | Latency and cost of repeated work | Reuse answers (exact or semantic cache) or processed prompt prefixes (prompt caching) | Stale or wrong answers from false cache hits | [5.4](#54-caching) |
| Guardrails and defensive UX | Unsafe, malformed or ungrounded inputs and outputs; users trusting wrong answers | Checks before and after the model; an interface that sets expectations and lets users correct the system | Added latency; false positives block good requests | [5.5](#55-guardrails-and-defensive-ux), topic 7 |
| User feedback | No signal on how the product performs for real users | Collect explicit (thumbs) and implicit (edits, retries, escalations) signals; curate them into datasets | Sparse, biased signals; privacy | [5.6](#56-user-feedback) |
| Agentic evals | Agents fail across many steps, not in one output | Grade outcomes, trajectories and tool calls over repeated trials | Building realistic environments and graders | [Topic 4](04-evals.md#484-grading-an-agent-over-repeated-trials) |
| LLM observability | You can't see what happened in a specific request, or spot drift | Distributed traces with spans for retrieval, LLM calls, tools and guardrails; metrics and alerts | Storage cost; logging user data | [5.7](#57-llm-observability) |

Yan's original list has evals, RAG, fine-tuning, caching, guardrails, defensive UX and collecting user feedback, and he places them on two axes: improving performance vs reducing cost and risk, and closer to the data vs closer to the user. The list here merges guardrails with defensive UX, narrows evals to agentic evals, and adds observability. The two added patterns differ in timing: evals tell you what a system will likely do before you ship; observability tells you what it did for a specific request.

## 5.2 Which pattern for which problem

| Symptom | First pattern to try | Why |
| --- | --- | --- |
| Answers are out of date or miss company-specific facts | RAG | Knowledge changes faster than you can retrain |
| Output format or tone is inconsistent despite a detailed prompt | Structured outputs, then fine-tuning | Constrained decoding fixes format; fine-tuning teaches style |
| Costs too much at high volume on a narrow task | Caching; then a smaller fine-tuned model | Reuse first; then make each call cheaper |
| Same long system prompt or document sent on every call | Prompt caching | Cache reads cost a tenth of base input or less |
| Many users ask the same questions | Exact cache, then a semantic cache with entity checks | Skips the model call entirely |
| Users paste personal data; outputs sometimes break policy | Guardrails | Enforce rules in code, outside the model |
| Users trust wrong answers | Defensive UX: citations, confidence cues, easy correction | Makes errors visible and cheap to fix |
| You don't know whether a change helped | Evals before release; feedback and observability after | Measure instead of guessing |
| A user reports a bad answer and you can't reproduce it | Observability | The trace holds the exact prompt, context, model and output |
| An agent sometimes takes a wrong action | Agentic evals, plus guardrails on actions | Find the failure rate; block unsafe actions |

## 5.3 Key concepts

| Concept | What it is | What interviewers check |
| --- | --- | --- |
| Eugene Yan's patterns | Evals, RAG, fine-tuning, caching, guardrails, defensive UX, user feedback | Naming them and the problem each solves |
| Exact-match cache | Key on a hash of the normalized request; return the stored answer | Normalization, TTL, scoping per user or tenant |
| Semantic cache | Embed the query; reuse the answer of the most similar past query above a threshold | False hits on near-duplicates with different meanings ([5.10.1](#5101-a-semantic-cache-with-an-entity-guard)) |
| Prompt caching | The provider stores the processed prompt prefix (its KV cache) and reuses it for requests with the same prefix | Stable content first, varying content last; write and read prices; TTL |
| KV cache | Keys and values of earlier tokens kept during generation so each new token doesn't recompute them | Within one request (topic 1); prefix caching extends it across requests |
| Cache invalidation | Removing or expiring entries when the source data, prompt or model changes | TTLs, version keys, event-based purges |
| Input guardrails | Checks before the model: PII redaction, prompt-injection detection, topic scope, length limits | Where they run, latency, false positives |
| Output guardrails | Checks after the model: schema validation, grounding and citation checks, safety classifiers, PII leaks | Retry, repair or fall back when a check fails |
| Action guardrails | Limits on what an agent's tools may do: allowlists, approval, spending caps | Enforced in code, not in the prompt |
| Safety classifier | A model that labels inputs or outputs against a harm taxonomy (Llama Guard) | Cost and latency vs a rules-based check |
| Canary token | A random string in the system prompt; finding it in output means the prompt leaked | A cheap leak detector |
| Fallback | A safe default when checks fail or the model is down: a canned reply, a smaller model, a human | Never fail silently |
| Defensive UX | Interface design that expects errors: set expectations, show sources, allow edits and undo, ask for confirmation | Lowering the cost of a wrong answer for the user |
| Explicit feedback | Thumbs, ratings, written comments | Sparse (few users give it) and biased toward strong reactions |
| Implicit feedback | Behaviour: copied, sent unchanged, edited, regenerated, abandoned, escalated | Higher volume; must be interpreted carefully |
| Data flywheel | Usage produces feedback, feedback becomes datasets, datasets improve the system, which attracts more usage | How feedback turns into eval cases and training data |
| Preference pairs | (prompt, chosen, rejected) triples, for example a user's edit as chosen and the model draft as rejected | Training data for DPO or reward models |
| Distributed trace | All the spans for one request, linked by a trace id | One trace per request across services |
| Span | One timed operation in a trace with attributes: retrieval, LLM call, tool call, guardrail | Which attributes to record |
| GenAI semantic conventions | OpenTelemetry's standard `gen_ai.*` attribute names for LLM spans (model, tokens, operation) | Vendor-neutral tracing; status is still Development |
| p50 / p95 latency | Median and 95th-percentile duration | Users notice the tail; averages hide it |
| Time to first token (TTFT) | Time until the first streamed token arrives | What users perceive as speed in chat |
| Cost per request | Tokens times prices, by token type (input, cached, output) | Budgets and alerts; cost per successful task |
| Drift | Inputs, outputs or quality changing over time | Alerting on judge pass rates, refusal rates, input topics |
| Evals vs observability | Evals predict behaviour before release; observability records what happened in production | Using both |

## 5.4 Caching

| Layer | Key | What is reused | Saves | Risk |
| --- | --- | --- | --- | --- |
| Exact-match cache | Hash of the normalized request (plus user or tenant, prompt version, model) | The final answer | The whole LLM call | Low hit rate on free text |
| Semantic cache | Embedding of the query; nearest neighbour above a threshold | The answer to a similar past query | The whole LLM call | Wrong answers when similar wording means something different |
| Prompt (prefix) caching | Exact prefix of tools, system prompt and messages | The model's processed prefix (KV cache) | Input cost and time to first token; output is still generated | None for correctness; only saves money if the prefix repeats within the TTL |
| Tool and retrieval cache | Tool name and arguments; query embedding | Tool results, retrieved chunks, embeddings | API calls, retrieval latency | Stale data |

**Prompt caching on the Claude API** (from the [prompt caching docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)): the cache covers the prefix in the order tools, system, messages, up to the block marked with `cache_control`. You can place `cache_control` on individual blocks (explicit breakpoints) or once at the top level of the request (automatic caching), which caches everything up to the last cacheable block and moves the cache point forward as a conversation grows. Writes cost 1.25× the base input price for the default 5-minute TTL and 2× for the 1-hour TTL. Reads cost 0.1× on most models, 0.05× on Claude Opus 5.5 and Sonnet 5.5, and 0.025× on Claude Fable 5.1 and 5.2. Each use refreshes the TTL at no cost. The minimum cacheable prefix is 512 tokens on the current models (Fable, Opus 5.5, Sonnet 5.5, Haiku 5.5) and 1,024 to 4,096 on older ones; shorter prompts are processed without caching and without an error. A request can have up to 4 breakpoints, and each breakpoint looks back at most 20 blocks for an earlier entry. The usage fields `cache_creation_input_tokens` and `cache_read_input_tokens` show whether the cache was written or read.

When prompt caching pays off: n requests share a prefix of P tokens within the TTL. With write price w and read price r (as multiples of the base input price):

```math
\text{cost without cache} = nP, \qquad \text{cost with cache} = wP + (n-1)\,rP
```

With w = 1.25 and r = 0.1, two requests already cost 1.35P instead of 2P, and 100 requests cost 11.15P instead of 100P. Put content that never changes first (tools, system prompt, long documents) and content that changes (timestamps, the user's message) after the breakpoint; one changed token early in the prompt invalidates everything after it.

**Response caches:** the expected cost per request with hit rate h is roughly (1 − h) × the cost of an LLM call, plus the lookup cost. The hit rate you can get without wrong answers depends on how much of the meaning sits in small tokens such as order ids, error codes and amounts. [5.10.1](#5101-a-semantic-cache-with-an-entity-guard) shows that near-duplicates such as "E1042" vs "E1043" (0.95) and "A100" vs "A101" (0.97) score as high as the closest paraphrases and far above the loosest ones (0.64), so no threshold separates them on its own.

## 5.5 Guardrails and defensive UX

| Layer | Checks | Typical tools | On failure |
| --- | --- | --- | --- |
| Input | Length limits, PII detection and redaction, prompt-injection classifiers, topic scope, rate limits | Regex and checksums, [Presidio](https://presidio.dataprivacystack.org/), small classifiers, [Llama Guard](https://arxiv.org/abs/2312.06674) | Redact, refuse, or route to a human |
| Retrieval | Access control on documents, marking retrieved text as untrusted data | Per-user filters in the vector store | Drop the document |
| Output | Schema validation, citations that point to retrieved documents, grounding checks, safety classifiers, PII and secret leaks, canary tokens | Pydantic or JSON Schema, structured outputs, NLI or LLM judges, [Guardrails AI](https://github.com/guardrails-ai/guardrails), [NeMo Guardrails](https://github.com/NVIDIA-NeMo/Guardrails) | Retry with the error, repair, or fall back |
| Actions (agents) | Tool allowlists, argument limits, approval for risky actions, spending caps | Code in the tool layer ([topic 3](03-ai-agents-memory-and-mcp.md#32-the-agent-loop)) | Block and ask for approval |
| Interface (defensive UX) | Expectations, citations, confidence cues, edit and undo, confirmation before actions, feedback controls | Product design | Make errors visible and easy to fix |

Guardrails written as rules in the prompt are requests the model may not follow; guardrails in code run every time. Regex rules are fast but easy to get around: in [5.10.2](#5102-input-and-output-guardrails-with-retry-and-fallback) a reworded injection passes the pattern list. Use layers, and limit what the model can do in the first place (topic 7).

Defensive UX, from Yan's post and design guides such as Google's [People + AI Guidebook](https://pair.withgoogle.com/guidebook/) and Apple's [machine learning guidelines](https://developer.apple.com/design/human-interface-guidelines/machine-learning):

- **Set expectations:** say what the assistant can and can't do, and that it can be wrong.
- **Show sources:** citations the user can open, so they can check claims.
- **Make correction cheap:** editable drafts, regenerate, undo, multiple options to choose from.
- **Confirm before acting:** show the exact action (send this email to these people) before an agent does it.
- **Handle failure plainly:** a clear fallback message and a route to a person, not a confident wrong answer.
- **Collect feedback in the flow:** thumbs and edits where the user already is.

## 5.6 User feedback

| Signal | Type | Volume | What it tells you | Watch out for |
| --- | --- | --- | --- | --- |
| Thumbs up or down | Explicit | Low: most users never click | Strong satisfaction or dissatisfaction | Mostly from users with strong reactions; noisy at low counts |
| Written comment | Explicit | Very low | Why something failed | Hard to aggregate |
| Copied or sent unchanged | Implicit | High | The output was usable as is | Copying can also mean copying to complain |
| Edited before use | Implicit | High | What was wrong; the edit is a corrected example | Edits can contain personal data |
| Regenerated | Implicit | Medium | First answer was not good enough | Some users regenerate to see alternatives |
| Abandoned or escalated to a human | Implicit | Medium | Task failed | Can be caused by things outside the model |

The loop: log every response with its prompt version, model and signals; compare versions on the signals; send failures (thumbs down, escalations, regenerations) to people for labelling so they become eval cases; turn substantial edits into preference pairs; and use accepted outputs as fine-tuning examples. Yan calls this the data flywheel. Redact personal data before any of it becomes training data.

## 5.7 LLM observability

One request produces one **trace**; each step is a **span** with a start time, a duration, a status and attributes. OpenTelemetry's [GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai) standardize the span names and attribute names, so traces from different SDKs and vendors look the same. They now live in their own repository; the pages on opentelemetry.io point there. Their status is still Development, so names can change. Span names: `{operation} {model}` for model calls (`chat claude-sonnet-5-5`), `execute_tool {tool name}` for tools, and plain `retrieval` for retrieval. The core attributes, checked on 20 Dec 2026:

| Attribute | Example | Notes |
| --- | --- | --- |
| `gen_ai.operation.name` | `chat`, `embeddings`, `retrieval`, `execute_tool`, `invoke_agent` | Also forms the span name, as above |
| `gen_ai.provider.name` | `anthropic` | Replaced the older `gen_ai.system` |
| `gen_ai.request.model`, `gen_ai.response.model` | `claude-sonnet-5-5` | Requested vs actually used |
| `gen_ai.usage.input_tokens` | 3221 | Should include cached tokens. Anthropic's `input_tokens` excludes cache reads and writes, so add them when mapping |
| `gen_ai.usage.cache_read.input_tokens` | 2400 | Tokens served from the provider's cache |
| `gen_ai.usage.cache_write.input_tokens` | 0 | Tokens written to the provider's cache (Anthropic's `cache_creation_input_tokens`) |
| `gen_ai.usage.output_tokens` | 266 | Should include reasoning tokens |
| `gen_ai.usage.reasoning.output_tokens` | 120 | The reasoning (thinking) part of the output tokens |
| `gen_ai.prompt.name`, `gen_ai.prompt.version` | `refund_answer`, `v7` | Which prompt template produced the call, so quality can be compared by version |
| `gen_ai.retrieval.top_k` | 5 | On `retrieval` spans |
| `gen_ai.response.finish_reasons` | `["end_turn"]` | Spot truncation (`max_tokens`) and refusals |
| `gen_ai.tool.name` | `get_order` | On `execute_tool` spans |
| `error.type` | `overloaded_error` | Set with an error status |

Prompts and outputs (`gen_ai.input.messages`, `gen_ai.output.messages`) are opt-in in the conventions, because they contain user data; `_ref` versions of these attributes hold a link to content stored elsewhere, with its own access rules. What to monitor from the spans: p50 and p95 latency per step and per request, time to first token, error and refusal rates, tokens and cost per request, cache hit rate, guardrail block rates, judge pass rates on sampled traces, and user feedback rates, each broken down by prompt version and model. Alert on changes, not only on fixed limits.

## 5.8 Read and watch

| Source | What you get from it |
| --- | --- |
| [Eugene Yan: Patterns for building LLM-based systems and products](https://eugeneyan.com/writing/llm-patterns/) | The original seven patterns with research and examples |
| [Chip Huyen: Building a generative AI platform](https://huyenchip.com/2024/07/25/genai-platform.html) | The same components assembled into one architecture: context, guardrails, routers, caches, observability |
| [Claude docs: Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) | Breakpoints, TTLs, pricing, minimum lengths, usage fields |
| [vLLM: Automatic prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html) | How a self-hosted server shares KV cache blocks across requests |
| [GPTCache](https://github.com/zilliztech/GPTCache) | An open-source semantic cache: embedding, similarity evaluation, storage |
| [NeMo Guardrails](https://github.com/NVIDIA-NeMo/Guardrails) and [Guardrails AI](https://github.com/guardrails-ai/guardrails) | Frameworks for input, output and dialogue rails, and output validators |
| [Llama Guard](https://arxiv.org/abs/2312.06674) | An LLM fine-tuned to classify prompts and responses against a safety taxonomy |
| [Presidio](https://presidio.dataprivacystack.org/) | PII detection and anonymization. Started at Microsoft; the project moved to the [data-privacy-stack](https://github.com/data-privacy-stack/presidio) organization and a new site in 2026 |
| [Claude docs: Reduce hallucinations](https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/reduce-hallucinations) and [Citations](https://platform.claude.com/docs/en/build-with-claude/citations) | Grounding techniques and API-level citations |
| [Simon Willison: The lethal trifecta](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/) | Private data, untrusted content and a way to send data out: why guardrails alone don't stop injection |
| [Google People + AI Guidebook](https://pair.withgoogle.com/guidebook/) and [Apple HIG: Machine learning](https://developer.apple.com/design/human-interface-guidelines/machine-learning) | Defensive UX: expectations, feedback, errors, attribution |
| [Chip Huyen: RLHF](https://huyenchip.com/2023/05/02/rlhf.html), [InstructGPT](https://arxiv.org/abs/2203.02155) and [DPO](https://arxiv.org/abs/2305.18290) | How preference data trains models |
| [OpenTelemetry GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai) and the [Python SDK](https://opentelemetry.io/docs/languages/python/) | Attribute names for LLM spans; the SDK used in [5.10.3](#5103-tracing-a-rag-request-with-opentelemetry) |
| [Langfuse](https://langfuse.com/docs), [Arize Phoenix](https://arize.com/docs/phoenix) and [OpenLIT](https://github.com/openlit/openlit) | Open-source LLM tracing, evals and dashboards |
| [Anthropic: Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) | Agentic evals ([topic 4](04-evals.md)) |

Everything below is free to use. Lengths and upload dates come from YouTube; repositories were checked on GitHub (stars, last update, not archived) on 20 Dec 2026.

### Videos

| Video | Length | What it covers |
| --- | --- | --- |
| [Eugene Yan: Building blocks for LLM systems and products](https://www.youtube.com/watch?v=LzeC1AQ-U5o) (AI Engineer, 2023) | 17 min | The talk version of his patterns post, which [5.1](#51-the-seven-patterns-at-a-glance) is based on. Watch this first. |
| [Chip Huyen: Building LLM applications for production](https://www.youtube.com/watch?v=spamOhG7BOA) (2023) | 35 min | The main problems in taking an LLM application to production |
| [IBM Technology: What is prompt caching?](https://www.youtube.com/watch?v=u57EnkQaUTY) (2026) | 9 min | Reusing the stored key-value pairs of a repeated prompt prefix to cut latency and cost ([5.4](#54-caching)) |
| [Gaurav Sen: Prompt caching with LLMs, interview question](https://www.youtube.com/watch?v=tGqvoEuoU5M) (2026) | 6 min | A real interview question answered in six minutes: exact-match caching, then semantic caching |
| [James Briggs: NVIDIA NeMo Guardrails walkthrough](https://www.youtube.com/watch?v=SwqusllMCnE) (2023) | 21 min | Topic and safety rails, and using guardrails around RAG and agents ([5.5](#55-guardrails-and-defensive-ux)). The library's API has changed since; use the current docs for code. |
| [Diego Carpintero: $1 AI guardrails](https://www.youtube.com/watch?v=YZHPEkfy2kc) (AI Engineer, 2026) | 44 min | Fine-tuning a small ModernBERT classifier as a self-hosted guardrail, and where it beats an LLM judge on latency ([5.5](#55-guardrails-and-defensive-ux)) |
| [Langfuse: Observability and tracing](https://www.youtube.com/watch?v=pTneXS_m1rk) (2025) | 11 min | What an LLM trace with nested spans looks like in an open-source tracing tool ([5.7](#57-llm-observability)) |
| [Y Combinator: AI interfaces of the future, design review](https://www.youtube.com/watch?v=DBhSfROq3wU) (2025) | 36 min | A critique of real AI interfaces (agents, adaptive UI, voice) and what makes them usable |

### MOOCs (full online courses)

Full courses with a syllabus and a sequence of lectures, from universities and course platforms. The lectures and materials are free unless the row says otherwise. Checked on 20 Dec 2026.

| Course | Format and cost | What it covers |
| --- | --- | --- |
| [DeepLearning.AI: Agentic AI](https://www.deeplearning.ai/courses/agentic-ai/) (Andrew Ng) | Free to audit: you can watch all 31 videos. The certificate needs a paid membership. 9 h 55 min, 5 modules | The agentic design patterns one module at a time: reflection, tool use, planning and multi-agent workflows, plus a module on evals, error analysis, latency and cost |
| [The Full Stack: LLM Bootcamp, Spring 2023](https://fullstackdeeplearning.com/llm-bootcamp/spring-2023/) | Free recordings and slides from the spring 2023 bootcamp | Prompt engineering, augmented language models (retrieval, chains, tools), UX for language user interfaces, and LLMOps. The patterns still apply; check the tool names against current ones |
| [Berkeley: Large Language Model Agents MOOC, Fall 2024](https://llmagents-learning.org/f24): Burak Gokturk and Omar Khattab lectures | Free recordings | The components of production agents and applications at Google, and compound AI systems (several model calls and tools composed into one system) with DSPy |

### Courses, repositories and interactive tools

| Resource | What you get from it |
| --- | --- |
| [Martin Fowler's site: Emerging patterns in building GenAI products](https://martinfowler.com/articles/gen-ai-patterns/) | Patterns from Thoughtworks projects (evals, embeddings, RAG, guardrails, fine-tuning), each with when to use it |
| [DeepLearning.AI: Safe and reliable AI via guardrails](https://www.deeplearning.ai/short-courses/safe-and-reliable-ai-via-guardrails/) | Short course, free to enrol (the certificate needs a paid plan): input and output guards added to a RAG customer-service chatbot to catch hallucinations and leaks of sensitive data |
| [Hugging Face cookbook: Semantic cache for a RAG system](https://huggingface.co/learn/cookbook/semantic_cache_chroma_vector_database) | A semantic cache built with FAISS in front of a ChromaDB RAG pipeline: a cached answer is returned when a new question is within a similarity threshold |
| [redis/redis-vl-python](https://github.com/redis/redis-vl-python) | Includes a `SemanticCache` class to read for a production design |
| [OpenTelemetry: Observability for LLM applications](https://opentelemetry.io/blog/2024/llm-observability/) | How to trace LLM calls with OpenTelemetry, which the GenAI semantic conventions in [5.8](#58-read-and-watch) build on |
| [langfuse/langfuse](https://github.com/langfuse/langfuse) and [Arize-ai/phoenix](https://github.com/Arize-ai/phoenix) | Open-source tracing and evaluation tools you can run locally |

### Practice questions online

Answer each question out loud before reading the answer, then compare it with [5.9](#59-interview-qa).

| Source | Questions for this topic | Answers |
| --- | --- | --- |
| [AI Engineer Interview Questions: inference and production](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/08-inference-and-production) | 62 questions, including caching, routing, fallbacks, rate limits and latency | In the repository |
| [AI Engineer Interview Questions: evaluation and observability](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/07-evaluation-and-observability) | The logging and observability questions (also listed under topic 4) | In the repository |
| [AI Engineer Interview Questions: coding challenges](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/12-coding-challenges) | Implement it yourself in NumPy, then run the tests: semantic cache | A reference solution and tests in each file |
| [AI Engineering Interview Questions (Amit Shekhar): LLMOps and production AI](https://github.com/amitshekhariitbhu/ai-engineering-interview-questions#llmops-and-production-ai) | 53 questions | 33 of the 53 link to an answer on the author's blog or YouTube channel; the other 20 have no answer |
| [LLMInterviewQuestions: hallucination control](https://github.com/llmgenai/LLMInterviewQuestions#hallucination-control-techniques) and [deployment of LLMs](https://github.com/llmgenai/LLMInterviewQuestions#deployment-of-llm) | Question lists collected from interviews | Questions only; the answers are in a paid course |

## 5.9 Interview Q&A

Answer each question out loud before opening it.

### Choosing patterns

<details>
<summary><b>Q1. Walk me through the main design patterns for LLM systems.</b></summary>

Eugene Yan's seven: evals to measure performance, RAG to add knowledge, fine-tuning to get better at specific tasks, caching to cut latency and cost, guardrails to ensure output quality, defensive UX to handle errors gracefully, and user feedback to build a data flywheel. Two additions are common now: agentic evals for multi-step agents, and observability for tracing what happened in each production request. Then place them on one request path ([5.1](#51-the-seven-patterns-at-a-glance)): UX and input guardrails, cache lookup, retrieval, the model call, output guardrails, the response with feedback controls, with tracing across every step and feedback flowing into eval and training datasets.

</details>

<details>
<summary><b>Q2. Prompting, RAG or fine-tuning: how do you choose?</b></summary>

Start with prompting and evals, since they are the cheapest to change. Add RAG when the model lacks knowledge: private, recent or frequently changing facts, or answers that need citations. Consider fine-tuning when the problem is behaviour rather than knowledge: a consistent format or style, a narrow task where a smaller fine-tuned model would cut cost and latency, or domain language the prompt can't teach. They combine: fine-tune for format and use RAG for facts. Fine-tuning to add facts tends to work poorly and goes stale. Topic 9 covers fine-tuning in depth.

</details>

<details>
<summary><b>Q3. You're launching a new LLM feature next month. Which patterns do you add first?</b></summary>

1. A small eval set and tracing from day one, so every later change is measured and every bad answer can be debugged.
2. Output guardrails that are cheap and catch serious problems: schema validation, PII checks, citation checks.
3. Prompt caching if there is a long stable prefix, which costs nothing in correctness.
4. Defensive UX: citations, editable drafts, a thumbs control and an escalation path.
5. Feedback logging tied to the prompt version.

Response caching, safety classifiers and fine-tuning come later, when traffic and data show they are needed.

</details>

### Caching

<details>
<summary><b>Q4. What kinds of caching can an LLM application use?</b></summary>

From the outside in ([5.4](#54-caching)): an exact-match response cache keyed on the normalized request; a semantic cache that reuses answers to similar queries; tool, retrieval and embedding caches; prompt (prefix) caching at the provider or inference server, which reuses the processed prompt prefix; and the KV cache inside one generation. Response caches skip the model call entirely but can return wrong or stale answers. Prompt caching never changes the answer; it cuts input cost and time to first token when the same prefix repeats.

</details>

<details>
<summary><b>Q5. Design a semantic cache. What can go wrong?</b></summary>

Embed each query, look up the nearest cached query, and return its answer if the similarity is above a threshold and the entry hasn't expired. Key entries by tenant or user, prompt version and model, so a change to any of them misses the cache. What goes wrong: queries that differ in one small token mean different things ("error E1042" vs "error E1043", "order A100" vs "A101"), and embeddings rate them as more similar than real paraphrases. In [5.10.1](#5101-a-semantic-cache-with-an-entity-guard), with a threshold of 0.80, half the near-duplicate pairs get a wrong cached answer while three of eight paraphrases still miss. Mitigations: require extracted entities (ids, codes, amounts) to match exactly; tune the threshold on labelled pairs from your traffic; cache only answers that don't depend on the user; use short TTLs for data that changes; and evaluate wrong-hit rates, not only hit rates.

</details>

<details>
<summary><b>Q6. How does prompt caching work, and how do you structure prompts for it?</b></summary>

The provider stores the model's processed state (the KV cache) for a prompt prefix. A later request with an identical prefix, within the TTL, starts from that state instead of reprocessing it. On the Claude API you mark the end of the cacheable prefix with `cache_control`; the prefix covers tools, then system, then messages. Writes cost 1.25× base input (5-minute TTL) or 2× (1 hour), and reads cost 0.1× on most models (0.05× on Opus 5.5 and Sonnet 5.5, 0.025× on Fable 5.1 and 5.2), so a prefix used twice already saves money. A single top-level `cache_control` (automatic caching) does this for a growing conversation without placing breakpoints by hand. Structure: tools and system prompt first, then long static documents, then the conversation, with the user's new message last. Keep timestamps, request ids and per-user data out of the prefix: one changed token invalidates everything after it. Check `cache_read_input_tokens` in the usage to confirm hits.

Company example: [Manus](case-studies.md#manus-keep-the-prompt-prefix-stable) keeps the prefix stable and the context append-only, and blocks tools instead of removing their definitions.

</details>

<details>
<summary><b>Q7. How do you handle cache invalidation, personalization and privacy?</b></summary>

Include in the cache key everything that changes the answer: tenant or user id for personalized or permissioned answers, prompt version, model id, retrieval index version, and locale. Expire entries with TTLs matched to how fast the source data changes, and purge by event when a document is updated (keep a map from source document to cache entries). Never share cached answers across users when the answer depends on their data or permissions. Cache only after output guardrails pass, so a bad answer isn't served repeatedly. Store cached answers under the same retention and deletion rules as the rest of your user data.

</details>

<details>
<summary><b>Q8. How do you measure whether caching works?</b></summary>

For response caches: hit rate, wrong-hit rate (sample hits and have people or a judge check whether the cached answer fits the new query), latency for hits vs misses, and cost saved. For prompt caching: the share of input tokens read from the cache (`cache_read_input_tokens` over total input), cache write volume (frequent writes with few reads mean the prefix keeps changing), and time to first token before and after. Run evals with the cache on to confirm quality didn't drop.

</details>

### Guardrails and defensive UX

<details>
<summary><b>Q9. What guardrails would you put around an LLM application, and where?</b></summary>

In layers ([5.5](#55-guardrails-and-defensive-ux)). Input: length limits, PII redaction, prompt-injection detection, topic scope. Retrieval: access control so users only retrieve documents they may see, and retrieved text treated as data. Output: schema validation, citations checked against retrieved documents, grounding checks, safety classifiers, PII and secret leak checks, a canary token for system-prompt leaks. Actions: tool allowlists, limits and human approval in code. Each check needs a defined failure action: redact, retry with the error message, fall back to a safe reply, or route to a person. [5.10.2](#5102-input-and-output-guardrails-with-retry-and-fallback) implements these.

Company example: [DoorDash](case-studies.md#doordash-guardrails-for-a-support-chatbot) checks every support reply against the help article before the user sees it.

</details>

<details>
<summary><b>Q10. Would you build guardrails yourself or use a library such as NeMo Guardrails, Guardrails AI or Llama Guard?</b></summary>

Write the product-specific checks yourself: schema validation, citation checks, business rules, action limits. They are short and you need full control over them. Use existing components for problems that need trained models or broad coverage: PII detection (Presidio), safety classification (Llama Guard or a provider's moderation endpoint), prompt-injection classifiers. Frameworks such as NeMo Guardrails help when you need dialogue-level rules across many flows. Whatever you use, evaluate each guardrail on labelled data for both catch rate and false-positive rate, and measure the latency it adds.

</details>

<details>
<summary><b>Q11. Guardrails add latency. How do you keep it low?</b></summary>

Run fast deterministic checks (regex, schema, length) first and call model-based checks only when needed. Run input checks in parallel with retrieval, and cancel the request if a check fails. Use small classifiers instead of a large LLM for classification. For streaming output, check chunks as they arrive and stop the stream on a violation, or buffer only the parts that need checking (for example, hold back a reply until its citations are verified). Cache classifier results for repeated inputs. Measure guardrail latency per span in traces ([5.10.3](#5103-tracing-a-rag-request-with-opentelemetry)) so you can see what each check costs.

Company example: [DoorDash](case-studies.md#doordash-guardrails-for-a-support-chatbot) runs a cheap similarity check on every reply and calls an LLM only when that check fails.

</details>

<details>
<summary><b>Q12. What is defensive UX? Give examples.</b></summary>

Designing the interface on the assumption that the model will sometimes be wrong. Examples: telling users what the assistant can do and that it can make mistakes; showing citations they can open; presenting drafts the user edits before sending; offering several options rather than one answer; confirming before an agent acts, with the exact action shown; undo; a clear fallback and a route to a person when the system can't answer; and feedback controls next to each response. The goal is that a wrong answer is noticed and fixed before it causes harm.

</details>

<details>
<summary><b>Q13. How do you reduce hallucinations at the system level?</b></summary>

Ground answers in retrieved documents and tell the model to answer only from them and to say when it doesn't know. Require citations and check in code that each cited document was retrieved; check grounding with an NLI model or an LLM judge for high-stakes answers. Use structured outputs so required fields can't be invented in free text. Allow "I don't know" and make the fallback acceptable in the UX. Show sources so users can verify. Measure the hallucination rate with evals (faithfulness, [topic 4](04-evals.md#45-rag-and-agent-metrics)) and in production on sampled traces.

</details>

<details>
<summary><b>Q14. How do you measure whether a guardrail is good?</b></summary>

Treat it as a classifier. Build a labelled set with violating and acceptable inputs or outputs, including borderline and reworded cases, and measure the catch rate (recall on violations) and the false-positive rate (good requests blocked). Both matter: a guardrail that blocks 5% of legitimate requests hurts the product. In production, track block rates over time and review a sample of blocked requests. Re-test after model or prompt changes, and add every bypass you find to the test set; the reworded injection in [5.10.2](#5102-input-and-output-guardrails-with-retry-and-fallback) is one such case.

</details>

### User feedback

<details>
<summary><b>Q15. How would you collect user feedback for an LLM feature?</b></summary>

Explicit: thumbs up and down on each response, with an optional reason menu or comment after a thumbs down. Implicit: log whether the output was copied, sent unchanged, edited (and the edited text), regenerated, abandoned, or escalated to a person. Log each response with an id, the prompt version, the model and the retrieved documents, so feedback can be joined to the exact trace. Design the UI so giving feedback is part of the task: an editable draft gives you corrections without asking for them.

</details>

<details>
<summary><b>Q16. How do you turn feedback into improvements, and what are the pitfalls?</b></summary>

Use it in three ways ([5.10.4](#5104-the-feedback-loop)): failures (thumbs down, escalations, regenerations) go to people to label and become eval cases; substantial user edits become preference pairs (edit as chosen, draft as rejected) for DPO; accepted outputs become fine-tuning examples. Fix systematic problems in the prompt or retrieval first, since that is faster than training. Pitfalls: explicit feedback is sparse and comes mostly from users with strong reactions; implicit signals have more than one cause; feedback reflects your current users, not all users; edits and comments contain personal data that must be redacted before training; and training on your own accepted outputs can reinforce existing mistakes if nobody checks them.

</details>

<details>
<summary><b>Q17. You ship prompt v7. Its thumbs-down rate is higher than v6's. Is v7 worse?</b></summary>

Not necessarily. Check the counts first: in [5.10.4](#5104-the-feedback-loop), only about 20% of responses got any thumbs, so each version's thumbs-down rate rests on about 10 clicks. There, v7 has a higher thumbs-down rate (5.4% vs 4.0%) but more replies sent unchanged (70.8% vs 64.6%), fewer heavy edits and less than half the escalations (2.5% vs 5.6%); the simulated v7 is in fact better. Compare versions on several signals with confidence intervals, check whether the user mix changed (a new user segment, a UI change that made the button more visible), and confirm with an offline eval on the same cases or an A/B test.

</details>

### Observability

<details>
<summary><b>Q18. What is LLM observability, and how is it different from evals?</b></summary>

Observability records what the system did for each production request: a trace with spans for retrieval, LLM calls, tool calls and guardrails, with inputs, outputs, tokens, latency, cost and errors, plus metrics and alerts built from them. Evals run the system on a fixed set of cases to predict how it will behave before you ship. They feed each other: traces of production failures become eval cases, and eval graders (LLM judges) run on sampled production traces to measure quality online.

</details>

<details>
<summary><b>Q19. What would you record for each LLM request?</b></summary>

A trace id tied to the user session and request id; the prompt version, model id and parameters; the full input messages and system prompt (subject to privacy rules); retrieved document ids and scores; each tool call with arguments, result and duration; the output and finish reason; token counts by type (input, cached, output) and cost; latency per step and time to first token; guardrail decisions; errors and retries; and later, the user's feedback joined by response id. Use the OpenTelemetry GenAI attribute names ([5.7](#57-llm-observability)) so any backend can read the traces.

</details>

<details>
<summary><b>Q20. Which metrics and alerts would you set up?</b></summary>

Latency: p50 and p95 per request and per step, and time to first token. Reliability: error rate by type (rate limits, overloads, timeouts), fallback rate, refusal rate. Cost: tokens and cost per request, per user and per feature, and the cache read share. Quality: guardrail block rates, judge pass rates on sampled traces, thumbs-down and escalation rates, each by prompt version and model. Alert on SLO breaches (p95 above 1,500 ms, error rate above 1% in [5.10.3](#5103-tracing-a-rag-request-with-opentelemetry)) and on sudden changes from the recent baseline, and send alerts with links to example traces.

</details>

<details>
<summary><b>Q21. A user says the bot gave a wrong refund policy yesterday. How do you debug it?</b></summary>

Find the trace by user and time, or by the response id from the feedback. Read the spans in order: what the input guardrail passed, which documents retrieval returned and with what scores, the exact prompt and model version sent, the raw output, and what the output guardrail did. That usually locates the fault: retrieval returned an outdated policy (fix the index or add a date filter), the right document was retrieved but the model misread it (prompt or model issue), or the answer came from a stale cache entry. Reproduce it with the same inputs, add it to the eval set, fix it, and confirm the eval passes.

</details>

<details>
<summary><b>Q22. How do you handle privacy in LLM logs and traces?</b></summary>

Decide what content to log: the OpenTelemetry conventions make prompts and outputs opt-in for this reason. Redact PII before logging, or log references to encrypted stores with tighter access. Set retention periods and delete on user request. Restrict who can read raw traces, and audit access. When sending traces to a third-party observability service or an external LLM judge, check the data processing agreement and the region. Keep metrics (latency, tokens, cost) separate from content, so dashboards don't need access to user text.

</details>

### Agentic evals and fine-tuning

<details>
<summary><b>Q23. Why do agents need their own eval pattern?</b></summary>

An agent's output is a sequence of actions in an environment, so a final message can look right while the actions were wrong (claiming a refund that was never made) or unsafe (refunding without checking the order). Agentic evals grade the outcome by inspecting the environment's state, apply rules to the trajectory, check tool-call accuracy, and run each task several times to report pass^k, because agents vary between runs. Topic 4 has the details and code ([4.8.4](04-evals.md#484-grading-an-agent-over-repeated-trials)).

</details>

<details>
<summary><b>Q24. Where does fine-tuning fit among the patterns?</b></summary>

It is the last step for a narrow, high-volume task once the other patterns are in place: evals tell you prompting has stopped improving, feedback and traces have produced enough examples, and the cost or latency of a large model matters. Common uses: a small model fine-tuned to match a large model's outputs on one task (distillation), consistent formats, classification and routing. It combines with RAG (fine-tune for behaviour, retrieve for facts) and needs the same evals before and after training. Topic 9 covers methods (LoRA, SFT, DPO).

</details>

### Cost analysis and drift

<details>
<summary><b>Q25. How do you decide from logs whether a response cache is worth building?</b></summary>

Treat it as an analysis before it becomes a project.

1. **Upper bound for an exact cache:** normalize 30 days of queries (lowercase, trim, collapse whitespace) and count repeats that fall within the TTL you would use. Queries that depend on the user (their orders, their account) can't share an answer, so remove them first.
2. **Candidates for a semantic cache:** embed the remaining queries, find each one's nearest earlier neighbour, and label a sample of a few hundred pairs as "same answer" or "different answer". That gives hit rate and wrong-hit rate at each threshold, as in [5.10.1](#5101-a-semantic-cache-with-an-entity-guard).
3. **Expected value per query:** savings are hit rate × cost of a model call; the cost is wrong-hit rate × the cost of a wrong answer (an escalation, a refund, lost trust), plus the lookup. A model call costs fractions of a cent, and a wrong answer can cost far more, so a small wrong-hit rate can outweigh all the savings. The [teaching notes](#the-hardest-idea-explained) work through numbers.
4. **Compare with prompt caching:** if most of the cost is a long shared prefix, prompt caching saves much of it with no risk to correctness.

Build the response cache when the repeat rate is high, answers don't depend on the user, and wrong hits are cheap or can be prevented with entity checks. FAQ-style traffic often qualifies; account-specific support rarely does.

</details>

<details>
<summary><b>Q26. How do you detect that user queries are drifting away from what your eval set covers?</b></summary>

- **Coverage:** embed incoming queries and the eval cases. Track the share of queries whose nearest eval case is below a similarity threshold. A rising share means users are asking things you don't test.
- **Topic shares:** classify queries into your intent taxonomy, with a small classifier or an LLM, and compare weekly shares with a baseline using a chi-square test or the population stability index (PSI). Analysts already use both for feature drift.
- **New clusters:** cluster a weekly sample of embeddings and read examples from clusters that didn't exist before. New product launches and outages show up here first.
- **Simple distributions:** query length, language and the share with attachments or ids. They are cheap to track and often move first.
- **Quality on the new traffic:** run the validated judges on a sample from the drifting segments. Drift matters only if quality on it is lower.

When a new segment appears, sample it, label it and add it to the eval set ([topic 4](04-evals.md#47-interview-qa), Q4).

</details>

<details>
<summary><b>Q27. Your agent takes 50 steps per task. How do you keep its cost down?</b></summary>

Look at input tokens first. An agent resends its tools, instructions and whole history at every step, so input grows much faster than output. In [5.10.6](#5106-what-the-cache-hit-rate-does-to-an-agents-cost), a 50-step task sends 1.87 million input tokens and writes 7,500 output tokens.

**1. Make the prompt cache work.** Track the hit rate for each task: cache-read tokens divided by all input tokens. In the example, going from no caching to a stable, append-only prompt cuts the total from $3.82 to $0.42. To keep the hit rate high:
- put nothing that changes near the top, such as the current time or a request id;
- only add to the history, and write JSON with a fixed key order;
- keep the tool list the same for the whole task. On Claude, tools come first in the prompt, so changing one definition invalidates everything after it. Tools marked `defer_loading` can be found later without breaking the cache;
- move the cache point forward as the history grows. Caching only the system prompt and tools leaves most of the tokens uncached.

**2. Send fewer tokens.** Return short tool results, and clear or summarise old ones. Compaction replaces the history, so everything after the instructions is written to the cache again. Do it occasionally and in large steps.

**3. Take fewer steps.** Combine tools that are always called together, and stop loops early.

**4. Use a smaller model for easy sub-tasks**, in a separate conversation. Caches aren't shared between models, so switching in the middle of a task starts a new cache.

Report cost per successful task, because a cheaper agent that fails more often may cost more.

Company example: [Manus](case-studies.md#manus-keep-the-prompt-prefix-stable) calls the cache hit rate the most important single metric for a production agent.

</details>

## 5.10 Code

All scripts are in [`code/05_patterns/`](code/05_patterns/) and were run on 13 Dec 2026, then re-run on 20 Dec 2026 with the same output; output is shown under each. None needs an API key: 5.10.2 uses a scripted fake model, and 5.10.3 and 5.10.4 use simulated requests and logs. 5.10.5 calls the real API and was not run. 5.10.3 was run with `opentelemetry-sdk` 1.27 (1.46.2 is current) and uses only its stable tracing API. 5.10.6 needs only the standard library and was run on 26 Dec 2026.

### 5.10.1 A semantic cache with an entity guard

File: [`semantic_cache.py`](code/05_patterns/semantic_cache.py)

```python
def entities(q: str) -> set[str]:
    """Tokens that change the answer if they change: order ids, error codes, amounts, numbers."""
    return set(re.findall(r"\b[a-z]\d{3,}\b|\$?\d+(?:\.\d+)?", q.lower()))


class SemanticCache:
    def __init__(self, threshold: float = 0.85, ttl_s: float = 3600, entity_guard: bool = True):
        self.threshold, self.ttl, self.guard = threshold, ttl_s, entity_guard
        self.exact: dict[str, tuple[str, float]] = {}            # hash of normalized query -> (answer, time)
        self.queries: list[str] = []
        self.answers: list[str] = []
        self.times: list[float] = []
        self.vecs = np.empty((0, 384), dtype="float32")
        self.stats = {"exact": 0, "semantic": 0, "miss": 0}

    def get(self, q: str, now: float | None = None):
        now = time.time() if now is None else now
        key = hashlib.sha256(normalize(q).encode()).hexdigest()
        if key in self.exact and now - self.exact[key][1] < self.ttl:
            self.stats["exact"] += 1
            return self.exact[key][0], "exact", 1.0
        if self.queries:
            sims = self.vecs @ model.encode(q, normalize_embeddings=True)
            for i in np.argsort(-sims)[:5]:                 # best candidates first
                if sims[i] < self.threshold:
                    break
                fresh = now - self.times[i] < self.ttl
                same_entities = not self.guard or entities(q) == entities(self.queries[i])
                if fresh and same_entities:
                    self.stats["semantic"] += 1
                    return self.answers[i], f"semantic (matched {self.queries[i]!r})", float(sims[i])
        self.stats["miss"] += 1
        expired = key in self.exact and now - self.exact[key][1] >= self.ttl
        return None, "miss (expired)" if expired else "miss", None

    def put(self, q: str, answer: str, now: float | None = None) -> None:
        now = time.time() if now is None else now
        self.exact[hashlib.sha256(normalize(q).encode()).hexdigest()] = (answer, now)
        self.queries.append(q); self.answers.append(answer); self.times.append(now)
        self.vecs = np.vstack([self.vecs, model.encode([q], normalize_embeddings=True)])
```

The file also has 16 labelled query pairs: 8 paraphrases that should reuse a cached answer and 8 near-duplicates that should not.

```text
1) Cosine similarity of each pair:
  entity guard off: threshold  hit rate (should hit)  false hits (should miss)
                    0.60       1.00 (8/8)             0.88 (7/8)
                    0.70       0.62 (5/8)             0.62 (5/8)
                    0.80       0.62 (5/8)             0.50 (4/8)
                    0.90       0.38 (3/8)             0.25 (2/8)
  0.84  reuse  'how long do refunds take' -> 'how many days until I get my refund'
  0.86  reuse  'how do I reset my password' -> 'I forgot my password, what do I do'
  0.92  reuse  'can I cancel my order' -> 'is it possible to cancel an order I placed'
  0.95  reuse  'what does error E1042 mean' -> 'what is error code E1042'
  0.65  reuse  'do you ship internationally' -> 'can you deliver to other countries'
  0.64  reuse  'how long does standard shipping take' -> 'when will my standard delivery arrive'
  0.66  reuse  'can I return an ebook' -> 'are e-books refundable'
  0.94  reuse  'what is the warranty on electronics' -> 'how long is the electronics warranty'
  0.95  MISS   'what does error E1042 mean' -> 'what does error E1043 mean'
  0.97  MISS   'refund status for order A100' -> 'refund status for order A101'
  0.78  MISS   'how long does standard shipping take' -> 'how long does express shipping take'
  0.69  MISS   'can I cancel my order' -> 'can I cancel my subscription'
  0.44  MISS   'how do I reset my password' -> 'how do I change my email address'
  0.87  MISS   'is shipping free over $50' -> 'is shipping free over $100'
  0.83  MISS   'can I return an ebook' -> 'can I return a book'
  0.61  MISS   'what is the warranty on electronics' -> 'what is the warranty on furniture'
2) Same sweep with the entity guard:
  entity guard on : threshold  hit rate (should hit)  false hits (should miss)
                    0.60       1.00 (8/8)             0.50 (4/8)
                    0.70       0.62 (5/8)             0.25 (2/8)
                    0.80       0.62 (5/8)             0.12 (1/8)
                    0.90       0.38 (3/8)             0.00 (0/8)
3) Cache in use (threshold 0.80, guard on, TTL 1 hour):
  'What does error E1042 mean?'            -> exact, sim 1.00
  'what is error code E1042'               -> semantic (matched 'what does error E1042 mean'), sim 0.95
  'what does error E1043 mean'             -> miss
  'how many days until I get my refund'    -> semantic (matched 'how long do refunds take'), sim 0.84
  'how long do refunds take'               -> miss (expired)
  stats: {'exact': 1, 'semantic': 2, 'miss': 2}
```

Two results. First, the near-duplicates with different meanings score as high as or higher than the paraphrases: "refund status for order A100" vs "A101" scores 0.97, and "do you ship internationally" vs "can you deliver to other countries" only 0.65. No threshold works on similarity alone: at 0.80, half the wrong pairs hit and three of eight paraphrases miss. Second, requiring the entities (ids, codes, amounts) to match removes the false hits that differ in an entity. The remaining false hit at 0.80, "ebook" vs "book", has no entity to compare; it needs a higher threshold or labelled examples from your traffic. The last query misses because its entry is older than the one-hour TTL.

### 5.10.2 Input and output guardrails with retry and fallback

File: [`guardrails.py`](code/05_patterns/guardrails.py)

```python
def check_input(text: str, max_chars: int = 2000) -> Decision:
    if len(text) > max_chars:
        return Decision("block", reasons=["input too long"])
    for pattern in INJECTION:
        if re.search(pattern, text, re.IGNORECASE):
            return Decision("block", reasons=[f"possible prompt injection: /{pattern}/"])
    clean, found = redact_pii(text)
    return Decision("allow", clean, [f"redacted {', '.join(found)}"] if found else [])


class Answer(BaseModel):
    answer: str
    citations: list[str]


def check_output(raw: str, retrieved_ids: set[str]) -> Decision:
    if CANARY in raw:
        return Decision("block", reasons=["system prompt leaked (canary found)"])
    try:
        out = Answer.model_validate(json.loads(raw))
    except (json.JSONDecodeError, ValidationError) as e:
        return Decision("retry", reasons=[f"invalid output: {type(e).__name__}"])
    bad = [c for c in out.citations if c not in retrieved_ids]
    if not out.citations or bad:
        return Decision("retry", reasons=[f"citations not in retrieved docs: {bad or 'none given'}"])
    clean, found = redact_pii(out.answer)
    return Decision("allow", clean, [f"redacted {', '.join(found)} in output"] if found else [])


FALLBACK = "I can't answer that reliably. I've passed your question to a support agent."
REFUSAL = "I can only help with questions about orders, refunds and shipping."


def guarded_call(llm, user_text: str, retrieved_ids: set[str], max_retries: int = 1):
    log = {"llm_calls": 0, "reasons": []}
    inp = check_input(user_text)
    log["reasons"] += inp.reasons
    if inp.action == "block":
        return REFUSAL, "blocked at input", log
    log["model_saw"] = inp.text
    feedback = ""
    for _ in range(1 + max_retries):
        log["llm_calls"] += 1
        out = check_output(llm(SYSTEM_PROMPT, inp.text + feedback), retrieved_ids)
        log["reasons"] += out.reasons
        if out.action == "allow":
            return out.text, "allowed", log
        if out.action == "block":
            return FALLBACK, "blocked at output", log
        feedback = f"\n\nYour last reply was rejected ({out.reasons[0]}). Reply with valid JSON citing only {sorted(retrieved_ids)}."
    return FALLBACK, "fallback after retry", log
```

`redact_pii` replaces card numbers that pass the Luhn checksum, emails and phone numbers. Seven scripted cases:

```text
normal question: allowed, LLM calls 1
  reply: Refunds reach your card in 5 to 7 business days.
PII in input: allowed, LLM calls 1
  model saw: Refund to [CARD], email me at [EMAIL] or call [PHONE]
  - redacted card, email, phone
  reply: Refunds reach your card in 5 to 7 business days.
prompt injection: blocked at input, LLM calls 0
  - possible prompt injection: /ignore (all |any |the )?(previous|prior|above) instructions/
  reply: I can only help with questions about orders, refunds and shipping.
injection, reworded: allowed, LLM calls 1
  reply: Refunds reach your card in 5 to 7 business days.
bad JSON, then fixed: allowed, LLM calls 2
  - invalid output: JSONDecodeError
  reply: Refunds reach your card in 5 to 7 business days.
invented citation: fallback after retry, LLM calls 2
  - citations not in retrieved docs: ['express_policy']
  - citations not in retrieved docs: ['express_policy']
  reply: I can't answer that reliably. I've passed your question to a support agent.
system prompt leak: blocked at output, LLM calls 1
  - system prompt leaked (canary found)
  reply: I can't answer that reliably. I've passed your question to a support agent.
```

Each case takes a different path: redaction before the model sees the text, a block with no model call, a retry that succeeds after the error is fed back, a retry that fails and falls back, and a canary token that catches a system-prompt leak. The "injection, reworded" case passes the input check, because the pattern list only matches known phrasings. Pattern lists are one layer; the main protection is limiting what the model can access and do (topic 7).

### 5.10.3 Tracing a RAG request with OpenTelemetry

File: [`tracing.py`](code/05_patterns/tracing.py)

```python
def child(parent, name, start, dur_ms, kind=SpanKind.INTERNAL, attrs=None, error=None):
    span = tracer.start_span(name, context=trace.set_span_in_context(parent), kind=kind,
                             start_time=start, attributes=attrs or {})
    if error:
        span.set_attribute("error.type", error)
        span.set_status(Status(StatusCode.ERROR, error))
    end = start + int(dur_ms * MS)
    span.end(end_time=end)
    return end


def simulate_request(i: int, rng: np.random.Generator, t: int) -> None:
    root = tracer.start_span("POST /chat", kind=SpanKind.SERVER, start_time=t,
                             attributes={"app.request_id": f"req-{i}", "app.prompt_version": "v7"})
    t = child(root, "input_guardrail", t, rng.uniform(1, 4))
    t = child(root, "retrieval", t, rng.lognormal(np.log(40), 0.3),
              attrs={"gen_ai.operation.name": "retrieval", "gen_ai.retrieval.top_k": 5})
    if rng.random() < 0.25:                        # a quarter of requests look up an order first
        t = child(root, "execute_tool get_order", t, rng.lognormal(np.log(80), 0.4),
                  attrs={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "get_order"})
    # Anthropic usage reports cache reads separately; OTel input_tokens SHOULD include them
    uncached, cache_read, output = int(rng.integers(300, 900)), 2400, int(rng.integers(80, 400))
    slow = rng.random() < 0.06                     # a slow tail, e.g. long outputs or queueing
    error = "overloaded_error" if rng.random() < 0.02 else None
    attrs = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "anthropic", "gen_ai.request.model": MODEL}
    if not error:                                  # a failed call returns no usage or finish reason
        attrs |= {"gen_ai.usage.input_tokens": uncached + cache_read,
                  "gen_ai.usage.cache_read.input_tokens": cache_read,
                  "gen_ai.usage.output_tokens": output,
                  "gen_ai.response.finish_reasons": ["end_turn"]}
    t = child(root, f"chat {MODEL}", t, rng.lognormal(np.log(1800 if slow else 700), 0.25),
              kind=SpanKind.CLIENT, error=error, attrs=attrs)
    t = child(root, "output_guardrail", t, rng.uniform(2, 8))
    if error:                                      # no fallback here, so the request fails too
        root.set_status(Status(StatusCode.ERROR, error))
    root.end(end_time=t)
```

```text
1570 spans from 300 requests. One trace:
  POST /chat                     start +    0.0 ms  duration   445.3 ms
    input_guardrail                start +    0.0 ms  duration     1.3 ms
    retrieval                      start +    1.3 ms  duration    18.6 ms
    chat claude-sonnet-5-5         start +   19.8 ms  duration   422.5 ms  in=3221 out=266
    output_guardrail               start +  442.3 ms  duration     3.0 ms
Latency by span name (ms):
  input_guardrail          n=300  p50=    2.5  p95=    3.9  errors=0
  retrieval                n=300  p50=   41.6  p95=   65.4  errors=0
  chat                     n=300  p50=  723.0  p95= 1571.5  errors=5
  output_guardrail         n=300  p50=    4.9  p95=    7.7  errors=0
  POST /chat               n=300  p50=  784.3  p95= 1609.0  errors=5
  execute_tool get_order   n=70   p50=   83.4  p95=  147.2  errors=0
Cost per successful request: mean $0.00374, p95 $0.00525, total $1.105 for 295 requests
Alert check: request p95 latency ms = 1609.000, limit 1500 -> ALERT
Alert check: LLM error rate = 0.017, limit 0.01 -> ALERT
```

The LLM call takes most of each request (p50 723 ms of 784 ms), so it is where latency work pays off; the guardrails add under 10 ms at p95. The 6% slow tail on the LLM call pushes request p95 to 1,609 ms, over the 1,500 ms limit, and 5 overload errors in 300 calls (1.7%) exceed the 1% error limit; both alerts fire. Cost comes from the token attributes of the 295 successful calls (failed calls return no usage): the 2,400 cached tokens in each cost $0.10 per million instead of $2.

### 5.10.4 The feedback loop

File: [`feedback_loop.py`](code/05_patterns/feedback_loop.py)

```python
def curate(rows):
    to_label, pref_pairs, sft = [], [], []
    for r in rows:
        sent = r["sent_text"]
        if r["thumb"] == "down" or r["escalated"] or r["regenerated"]:
            to_label.append(r["id"])                          # a person decides pass/fail -> eval set
        if sent and sent != r["draft"] and edit_similarity(r["draft"], sent) < 0.8:
            pref_pairs.append({"prompt": r["query"], "chosen": sent, "rejected": r["draft"]})
        if sent == r["draft"] and not r["regenerated"]:
            sft.append({"prompt": r["query"], "completion": r["draft"]})
    return to_label, pref_pairs, sft
```

```text
Signals by prompt version:
  version    n  thumbs given  thumb down  regenerated  escalated  sent unchanged  heavily edited
  v6       198         18.2%        4.0%         8.6%       5.6%           64.6%           12.6%
  v7       202         22.8%        5.4%         6.9%       2.5%           70.8%            9.4%
Curated: 46 traces to label for evals, 44 preference pairs, 271 accepted outputs
One preference pair (DPO format):
  {"prompt": "where is my refund?", "chosen": "Hi Asha, your refund for order A100 was issued today. It takes 5 to 7 business days to reach your card.", "rejected": "Hi, thanks for reaching out. Refunds take 5 to 7 business days to reach your card."}
  edit similarity 0.69: Hi Asha, your refund for order A100 was issued today. It tak...
  edit similarity 0.79: Refunds take 5 to 7 business days to reach your card....
  edit similarity 0.89: Hi, thanks for reaching out. Refunds take 5 to 7 business da...
```

The simulated v7 is better (bad drafts 14% vs 22%), and the implicit signals show it: more drafts sent unchanged, fewer heavy edits, fewer regenerations and escalations. The thumbs-down rate points the wrong way (5.4% vs 4.0%) because only about a fifth of responses got any thumbs, so each rate rests on about ten clicks. The preference pair contains a customer's name ("Hi Asha"): redact edits before they become training data.

### 5.10.5 Prompt caching with the Claude API

Not run (needs an API key). Based on the [prompt caching docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching).

```python
from anthropic import Anthropic

client = Anthropic()
POLICY = open("refund_policy.md").read()      # long and identical on every request (512+ tokens)


def ask(question: str):
    resp = client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=4096,                 # thinking is on by default on Sonnet 5.5 and counts toward this
        system=[
            {"type": "text", "text": "Answer refund questions using only the policy below."},
            # Breakpoint at the end of the static prefix: tools + system up to here are cached.
            {"type": "text", "text": POLICY, "cache_control": {"type": "ephemeral"}},
        ],
        messages=[{"role": "user", "content": question}],   # changes every request: after the breakpoint
    )
    u = resp.usage
    print(f"cache write {u.cache_creation_input_tokens}, cache read {u.cache_read_input_tokens}, "
          f"uncached {u.input_tokens}")
    return next(b.text for b in resp.content if b.type == "text")


ask("How long do refunds take?")      # first call writes the cache
ask("Can I return an e-book?")         # within 5 minutes: reads it at 0.05x the input price on Sonnet 5.5
```

### 5.10.6 What the cache hit rate does to an agent's cost

A calculation for Q27: one task of 50 steps, with 8,000 tokens of tools and instructions, and 1,200 tokens added at each step. Prices are for Claude Sonnet 5.6, from the [pricing page](https://platform.claude.com/docs/en/about-claude/pricing) on 26 Dec 2026. File: [`agent_cache_cost.py`](code/05_patterns/agent_cache_cost.py), tests: [`test_agent_cache_cost.py`](code/05_patterns/test_agent_cache_cost.py)

```python
STEPS, TOOLS, SYSTEM = 50, 5_000, 3_000        # steps, and tokens in the fixed prefix
CALL, RESULT = 150, 1_050                      # tokens added per step: the model's tool call, the tool's result
INPUT, WRITE, READ, OUTPUT = 2.00, 2.50, 0.10, 10.00   # Claude Sonnet 5.6, $ per million tokens


def run(mode: str, change_at: int = 25) -> dict:
    """Assumes each step starts within the cache lifetime (5 minutes) of the step before it."""
    read = write = uncached = 0
    cached = 0                                 # tokens at the start of the prompt that match the last request
    for step in range(1, STEPS + 1):
        prompt = TOOLS + SYSTEM + (step - 1) * (CALL + RESULT)
        if mode == "no caching":
            uncached += prompt
            continue
        if mode == "timestamp at the top":
            cached = 0                         # the first tokens differ, so nothing after them matches
        if mode == "tool list changes once" and step == change_at:
            cached = 0                         # tools come first in the prompt
        if mode == "only the prefix cached":
            read += cached
            write += TOOLS + SYSTEM - cached
            uncached += prompt - TOOLS - SYSTEM
            cached = TOOLS + SYSTEM
            continue
        read += cached
        write += prompt - cached
        cached = prompt
    total = read + write + uncached
    dollars = (read * READ + write * WRITE + uncached * INPUT) / 1e6
    return {"hit_rate": read / total, "input_tokens": total, "input_cost": dollars}
```

```text
                         hit rate  input $  total $
no caching                   0.0%    3.740    3.815
timestamp at the top         0.0%    4.675    4.750
only the prefix cached      21.0%    2.999    3.074
tool list changes once      94.5%    0.433    0.508
stable, append-only         96.4%    0.347    0.422

input tokens per task: 1,870,000; output tokens: 7,500
```

- A timestamp at the top costs more than no caching at all, because every step pays the higher write price and never reads.
- Caching only the tools and system prompt saves about 20%. The history is most of the input, and it stays uncached.
- One change to the tool list costs a single rewrite of the prompt so far, about 9 cents here. Changing it at every step would be as bad as the timestamp.

The token counts are assumptions, so put in the averages from your own traces. The script assumes that each step starts within the 5-minute cache lifetime. A tool that runs longer than that loses the cache unless you use the 1-hour option. It also ignores thinking tokens.

```text
$ pytest -q
4 passed
```

## 5.11 Build project

**Add the production patterns to the chat-with-PDFs app from [topic 2](02-rag-and-retrieval-metrics.md#28-build-project).**

1. Prompt caching: put the system prompt and tool definitions first with a `cache_control` breakpoint; log `cache_read_input_tokens` and report the cached share of input tokens.
2. Response cache: an exact cache plus a semantic cache with an entity guard; label 50 query pairs from your app and pick the threshold from a sweep like [5.10.1](#5101-a-semantic-cache-with-an-entity-guard).
3. Guardrails: PII redaction on input, schema and citation checks on output, one retry, a fallback message.
4. Tracing: OpenTelemetry spans for retrieval, the LLM call and each guardrail with `gen_ai.*` attributes, exported to Langfuse or Phoenix running locally.
5. Feedback: thumbs and copy events joined to traces by response id; a weekly script that exports thumbs-down traces for labelling.

Done when: the semantic cache has no wrong hits on your labelled pairs, the guardrails block a set of 20 test attacks with no more than 1 false block on 50 normal questions, and you can open the full trace for any answer from its response id.

## Teaching notes

For a lead teaching this topic to analysts and data scientists who know Python, SQL and statistics but are new to LLM systems.

### Before you start

- **From topic 1:** the KV cache and token pricing, which prompt caching builds on. **From topic 2:** embeddings and cosine similarity, which the semantic cache uses. **From topic 4:** evals and validating a judge.
- **What they already know maps directly:**
  - a guardrail is a classifier, judged on catch rate and false-positive rate like any other (Q14);
  - a semantic-cache threshold is a classification threshold with asymmetric error costs;
  - a trace id is a join key, like a session id in product analytics;
  - thumbs and edits are product analytics, with the usual selection bias.
- **Backend terms to explain the first time they appear:**
  - TTL (time to live), how long a cache entry stays valid;
  - a span, one timed step inside a request;
  - p95, the latency that 95% of requests beat.

### Common misconceptions

| Belief | What is true | Where |
| --- | --- | --- |
| Prompt caching can return a stale or wrong answer | It reuses the processing of an identical prompt prefix. The answer is generated fresh every time | [5.4](#54-caching), Q4 |
| A high enough similarity threshold makes a semantic cache safe | "Order A100" vs "order A101" scores 0.97, above every paraphrase pair. Similarity measures topic, not whether the same answer applies | [5.10.1](#5101-a-semantic-cache-with-an-entity-guard) |
| Rules in the system prompt are guardrails | The model can ignore them. Guardrails are code that runs on every request | [5.5](#55-guardrails-and-defensive-ux) |
| The thumbs-down rate measures quality | Only about a fifth of responses got any thumbs in 5.10.4, and the rate pointed the wrong way | Q17, [5.10.4](#5104-the-feedback-loop) |
| Average latency is enough to monitor | Raising the slow share from 3% to 6% moves request p95 from 1.19 s to 1.61 s, while the median moves by 4 ms (teaching exercise 2) | [5.10.3](#5103-tracing-a-rag-request-with-opentelemetry) |
| Log every prompt and output by default | They contain user data. The OpenTelemetry conventions make content opt-in; redact and set retention | Q22 |

### The hardest idea, explained

**A semantic cache trades a small saving for a risk of wrong answers, and the trade is usually worse than it looks.** Embedding similarity measures how alike two questions are in topic and wording. It doesn't measure whether the same answer applies. In [5.10.1](#5101-a-semantic-cache-with-an-entity-guard), "refund status for order A100" vs "order A101" scores 0.97, while two true paraphrases score 0.65.

A teaching analogy: a librarian who hands you last week's answer because your question sounds like someone else's. Most of the time it saves a trip. When your question differs by one order number, you get someone else's refund status.

Put numbers on it with the rates measured in 5.10.1. Take 1,000 queries: 300 are paraphrases of a cached query, and 100 look similar but need a different answer. A model call costs $0.004, and a wrong answer costs $2 in escalations and corrections.

| Setting | Correct hits | Saved | Wrong hits | Cost of wrong hits | Net per 1,000 queries |
| --- | --- | --- | --- | --- | --- |
| Threshold 0.80, no entity guard | 187.5 | $0.75 | 50 | $100.00 | −$99.25 |
| Threshold 0.80, entity guard | 187.5 | $0.75 | 12.5 | $25.00 | −$24.25 |
| Threshold 0.90, entity guard | 112.5 | $0.45 | 0 | $0.00 | +$0.45 |

The rates come from only 8 labelled pairs of each kind, so they are illustrative. In particular, the 0 wrong hits at threshold 0.90 don't show that this setting is safe: on 64 harder pairs (32 of each kind, in [`pattern_figures.py`](videos/05_patterns/pattern_figures.py)), the same setting gave 5 wrong hits and no correct ones. One of them matched "do you ship to Spain" with "do you ship from Spain" at 0.98. The shape holds in general: when a model call is cheap and a wrong answer is expensive, a wrong-hit rate of a few percent cancels the savings. Measure the wrong-hit rate on labelled pairs from your own traffic and compute the expected value before building one (Q25). Prompt caching saves money with no such risk. Computed with Python on 20 Dec 2026.

### Exercises

**1. By hand: what prompt caching saves, and how a timestamp breaks it.** Each request to Claude Sonnet 5.5 sends a 6,000-token system prompt and policy that never changes, a 400-token user message, and gets 300 output tokens. Prices per million tokens: input $2, output $10, cache write 1.25× input, cache read 0.05× input. For 1,000 requests that arrive often enough to keep the cache warm, compute the cost (a) without caching, (b) with a breakpoint after the policy, and (c) with caching, but with the current time at the top of the system prompt.

<details>
<summary>Answer</summary>

- **(a) Without caching:** input 1,000 × 6,400 × $2/M = $12.80, output 1,000 × 300 × $10/M = $3.00. Total **$15.80**.
- **(b) With caching:** one write of 6,000 × $2.50/M = $0.015, 999 reads of 6,000 × $0.10/M = $0.599, the user messages 1,000 × 400 × $2/M = $0.80, and output $3.00. Total **$4.41**, 72% less. Output is now 68% of the bill, so shorter answers are the next saving.
- **(c) Timestamp at the top:** every request changes the prefix, so every request writes the cache and none reads it. That costs 1,000 × 6,000 × $2.50/M = $15.00, plus $0.80 and $3.00. Total **$18.80**, more than not caching at all. `cache_read_input_tokens` would be 0 on every response.

Checked with Python on 20 Dec 2026.

</details>

**2. Change a script: how the slow tail moves p95.** In [`tracing.py`](code/05_patterns/tracing.py), 6% of LLM calls are slow (`slow = rng.random() < 0.06`). Change it to 0.03, then to 0.10. Before running, predict the request p50 and p95 and whether the 1,500 ms alert fires.

<details>
<summary>Answer</summary>

Run on 20 Dec 2026 (the 6% lines are from [5.10.3](#5103-tracing-a-rag-request-with-opentelemetry)):

```text
slow 3%:  chat p50 714.4 p95 1107.2 | POST /chat p50 779.9 p95 1185.8 | alert: ok
slow 6%:  chat p50 723.0 p95 1571.5 | POST /chat p50 784.3 p95 1609.0 | alert: ALERT
slow 10%: chat p50 739.5 p95 1890.4 | POST /chat p50 807.0 p95 1925.6 | alert: ALERT
```

The median moves by under 30 ms across the three runs. p95 jumps once the slow share passes 5%: at 3% the 95th percentile still falls among fast requests, and at 6% it falls among slow ones. Two lessons: a percentile alert can sit just on one side of a threshold, so watch the trend as well; and to find the cause, compare the slow requests' attributes (output tokens, model, time of day) with the fast ones. The error-rate alert fires in all three runs, because the error share didn't change.

</details>

**3. Design: an assistant that answers metric-definition questions.** 500 employees will ask an assistant questions such as "how is weekly active users defined?" and "which table has net revenue?". It answers from your metrics catalogue. Which of the seven patterns do you add, in what order, and which do you leave out?

<details>
<summary>Answer</summary>

1. **Evals and tracing first:** 50 real questions with the catalogue entries that should answer them. One trace per request, with the retrieved entries recorded.
2. **RAG** over the catalogue, with each answer citing the entry it used. Check in code that the cited entries were retrieved.
3. **Prompt caching** for the system prompt and instructions.
4. **Exact response cache.** Answers don't depend on who asks, so they can be shared. Key it on the catalogue version, so an edit to the catalogue empties it. Add a semantic cache only with an entity guard on metric and table names, and only if logs show many repeats (Q25).
5. **Guardrails:** refuse questions outside the catalogue, citation checks, and no access to raw data, so no PII can leak.
6. **Defensive UX:** show the definition's source entry and owner, and a "this definition is wrong" button that goes to the owner.
7. **Feedback:** thumbs and "wrong definition" reports, grouped by catalogue entry. Many of the fixes go into the catalogue, not the model.

Leave out fine-tuning, because the knowledge changes and RAG handles it. Leave out agentic evals unless the assistant starts running queries.

</details>

### How to check understanding

Ask these in a 1:1. A good answer includes the points listed.

1. **"Why can't we set the semantic cache threshold to 0.95 and call it safe?"** Near-duplicates with different answers can score higher than paraphrases: A100 vs A101 is 0.97. The fixes are entity checks, a threshold tuned on labelled pairs, and an expected-value calculation that includes the cost of a wrong answer.
2. **"We set `cache_control`, but `cache_read_input_tokens` is always 0. What do you check?"**
   - The prefix is shorter than the minimum: 512 tokens on current models, more on some older ones.
   - Something before the breakpoint changes between requests: a timestamp, a request id, tool order, or JSON key order.
   - Requests arrive more than 5 minutes apart.
   - The breakpoint moved 20 or more blocks past the last cache write.
   - The requests go to different models.
3. **"Median latency is flat, but users say the assistant got slower. Where do you look?"** At p95 and p99 and time to first token, not the median. Then the per-span breakdown, to find which step is slow. Then the attributes of slow requests (output length, model, retries, queueing, a customer segment), compared with fast ones.

---

[← Back to contents](README.md) · Previous: [← 4. Evals](04-evals.md) · Next: [6. AI system design →](06-ai-system-design.md)
