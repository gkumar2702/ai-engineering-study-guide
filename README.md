# AI Engineering Study Guide

Study notes for AI engineer, applied scientist and senior data scientist interviews. Each topic has the key concepts, primary sources to read, free videos, MOOCs (full online courses), courses and repositories, online practice questions, interview questions with model answers (click a question to show its answer), runnable Python code with its output, and a build project.

**Start with the [study guide](STUDY_GUIDE.md).** It has 13-week, 6-week and 2-week plans, a [dated 13-week plan](STUDY_GUIDE.md#dated-plan-11-january-to-11-april-2027) from 11 January to 11 April 2027, the order to take the topics in, which videos to watch first, which MOOC part to take each week and which full course to take afterwards, how the build projects connect, how to revise and run mock interviews, and how to answer questions about AI trends.

In total: 12 topics, 314 key concepts, 360 interview questions with answers, 93 code samples with 188 tests, 114 free videos (about 84 hours), 52 MOOC entries and 12 build projects.

The topics come from a list of 160+ concepts across 8 areas (20 per area, each area ending in a build project), plus 7 design patterns and a 12-stage roadmap. Each topic's build project starts from that list's project for its area.

## Contents

The lesson videos are in a [YouTube playlist](https://www.youtube.com/playlist?list=PLIggSWRWr4Yc), in the order to watch them.

| # | Topic | Start with | Contents | Videos | Lesson video |
| --- | --- | --- | --- | --- | --- |
| 1 | [LLM basics](01-llm-basics.md) | Tokenization, transformers, self-attention | 26 concepts, 24 Q&A, 6 code samples | 12 (16.5 h) | [33 min](https://youtu.be/rd89_vralvo) |
| 2 | [RAG and retrieval metrics](02-rag-and-retrieval-metrics.md) | Embeddings, cosine similarity, chunking | 22 concepts, 24 Q&A, 8 code samples | 8 (10.4 h) | [33 min](https://youtu.be/8ybST_Ywjqs) |
| 3 | [AI agents, memory and MCP](03-ai-agents-memory-and-mcp.md) | Tool calling, agent loop, ReAct, AI crawlers and llms.txt | 30 concepts, 38 Q&A, 10 code samples | 10 (6.2 h) | [34 min](https://youtu.be/bmxkaaWjA6M) |
| 4 | [Evals](04-evals.md) | Golden datasets, error analysis, LLM as a judge | 29 concepts, 28 Q&A, 5 code samples | 8 (5.1 h) | [32 min](https://youtu.be/ICwgSHPL8eU) |
| 5 | [Seven AI engineering design patterns](05-design-patterns.md) | RAG, caching, guardrails | 25 concepts, 27 Q&A, 6 code samples | 8 (3 h) | [28 min](https://youtu.be/GR6AqHK4zaw) |
| 6 | [AI system design](06-ai-system-design.md) | Model routing, fallbacks, semantic caching | 25 concepts, 28 Q&A, 6 code samples | 10 (6.3 h) | [29 min](https://youtu.be/eyj_TWrQY6E) |
| 7 | [AI security](07-ai-security.md) | Prompt injection, indirect injection, jailbreaks | 27 concepts, 29 Q&A, 4 code samples | 7 (3.9 h) | [28 min](https://youtu.be/PeimmbL8Pc0) |
| 8 | [Deployment](08-deployment.md) | API vs self-hosting, vLLM, continuous batching, model pinning | 27 concepts, 33 Q&A, 10 code samples | 6 (1.8 h) | [35 min](https://youtu.be/AeRX1yhlo7w) |
| 9 | [Fine-tuning](09-fine-tuning.md) | Fine-tune vs RAG vs prompt, LoRA, DPO, AI feedback, RL environments | 26 concepts, 43 Q&A, 16 code samples | 13 (6.4 h) | [34 min](https://youtu.be/dJKAY3pOVkw) |
| 10 | [Backend](10-backend.md) | APIs, auth, Postgres, Redis, queues, rate limits, streaming | 25 concepts, 27 Q&A, 6 code samples | 12 (4.3 h) | [34 min](https://youtu.be/3jfcZvQYEvE) |
| 11 | [Frameworks](11-frameworks.md) | LangGraph, LlamaIndex, agent SDKs, DSPy, choosing one | 25 concepts, 29 Q&A, 7 code samples | 9 (11.8 h) | [33 min](https://youtu.be/xHJjDcJO0Eo) |
| 12 | [Interpretability](12-interpretability.md) | SHAP, probes and steering, circuits, sparse autoencoders, CoT faithfulness | 27 concepts, 30 Q&A, 9 code samples | 11 (8.2 h) | [34 min](https://youtu.be/ZNeUSmJ6Vyo) |

**[Weekly study guides](study-guides/README.md):** one page per topic with tick boxes for each session, every interview question, and the week's case study.

**[Case studies](case-studies.md):** 12 published AI systems (Uber, DoorDash, GitHub, Notion, Stripe and others), with what each company claims, what it leaves out, and 60-second interview answers.

### Topic 1: LLM basics
[1.1 Request flow](01-llm-basics.md#11-how-one-request-flows-through-the-model) · [1.2 Key concepts](01-llm-basics.md#12-key-concepts) · [1.3 Formulas](01-llm-basics.md#13-core-formulas) · [1.4 Read and watch](01-llm-basics.md#14-read-and-watch) · [1.5 Interview Q&A](01-llm-basics.md#15-interview-qa) · [1.6 Code](01-llm-basics.md#16-code) · [1.7 Build project](01-llm-basics.md#17-build-project) · [Teaching notes](01-llm-basics.md#teaching-notes)

### Topic 2: RAG and retrieval metrics
[2.1 Pipeline](02-rag-and-retrieval-metrics.md#21-the-rag-pipeline) · [2.2 Key concepts](02-rag-and-retrieval-metrics.md#22-key-concepts) · [2.3 Formulas](02-rag-and-retrieval-metrics.md#23-core-formulas) · [2.4 Metrics worked by hand](02-rag-and-retrieval-metrics.md#24-retrieval-metrics-worked-by-hand) · [2.5 Read and watch](02-rag-and-retrieval-metrics.md#25-read-and-watch) · [2.6 Interview Q&A](02-rag-and-retrieval-metrics.md#26-interview-qa) · [2.7 Code](02-rag-and-retrieval-metrics.md#27-code) · [2.8 Build project](02-rag-and-retrieval-metrics.md#28-build-project) · [Teaching notes](02-rag-and-retrieval-metrics.md#teaching-notes)

### Topic 3: AI agents, memory and MCP
[3.1 Workflows vs agents](03-ai-agents-memory-and-mcp.md#31-workflows-vs-agents) · [3.2 Agent loop](03-ai-agents-memory-and-mcp.md#32-the-agent-loop) · [3.3 Key concepts](03-ai-agents-memory-and-mcp.md#33-key-concepts) · [3.4 MCP on one page](03-ai-agents-memory-and-mcp.md#34-mcp-on-one-page) · [3.5 Memory and state](03-ai-agents-memory-and-mcp.md#35-memory-and-state) · [3.6 Agents and crawlers on the web](03-ai-agents-memory-and-mcp.md#36-agents-and-crawlers-on-the-web) · [3.7 Read and watch](03-ai-agents-memory-and-mcp.md#37-read-and-watch) · [3.8 Interview Q&A](03-ai-agents-memory-and-mcp.md#38-interview-qa) · [3.9 Code](03-ai-agents-memory-and-mcp.md#39-code) · [3.10 Build project](03-ai-agents-memory-and-mcp.md#310-build-project) · [Teaching notes](03-ai-agents-memory-and-mcp.md#teaching-notes)

### Topic 4: Evals
[4.1 Eval loop](04-evals.md#41-the-eval-loop) · [4.2 Graders and types](04-evals.md#42-graders-and-types-of-evals) · [4.3 Key concepts](04-evals.md#43-key-concepts) · [4.4 Formulas](04-evals.md#44-core-formulas) · [4.5 RAG and agent metrics](04-evals.md#45-rag-and-agent-metrics) · [4.6 Read and watch](04-evals.md#46-read-and-watch) · [4.7 Interview Q&A](04-evals.md#47-interview-qa) · [4.8 Code](04-evals.md#48-code) · [4.9 Build project](04-evals.md#49-build-project) · [Teaching notes](04-evals.md#teaching-notes)

### Topic 5: Seven AI engineering design patterns
[5.1 At a glance](05-design-patterns.md#51-the-seven-patterns-at-a-glance) · [5.2 Which pattern](05-design-patterns.md#52-which-pattern-for-which-problem) · [5.3 Key concepts](05-design-patterns.md#53-key-concepts) · [5.4 Caching](05-design-patterns.md#54-caching) · [5.5 Guardrails and defensive UX](05-design-patterns.md#55-guardrails-and-defensive-ux) · [5.6 User feedback](05-design-patterns.md#56-user-feedback) · [5.7 Observability](05-design-patterns.md#57-llm-observability) · [5.8 Read and watch](05-design-patterns.md#58-read-and-watch) · [5.9 Interview Q&A](05-design-patterns.md#59-interview-qa) · [5.10 Code](05-design-patterns.md#510-code) · [5.11 Build project](05-design-patterns.md#511-build-project) · [Teaching notes](05-design-patterns.md#teaching-notes)

### Topic 6: AI system design
[6.1 Interview steps](06-ai-system-design.md#61-how-to-run-a-design-interview) · [6.2 Reference architecture](06-ai-system-design.md#62-reference-architecture) · [6.3 Key concepts](06-ai-system-design.md#63-key-concepts) · [6.4 Formulas](06-ai-system-design.md#64-back-of-envelope-formulas) · [6.5 Reliability](06-ai-system-design.md#65-reliability-errors-retries-fallbacks) · [6.6 Latency and cost levers](06-ai-system-design.md#66-latency-and-cost-levers) · [6.7 Worked designs](06-ai-system-design.md#67-three-worked-designs) · [6.8 Read and watch](06-ai-system-design.md#68-read-and-watch) · [6.9 Interview Q&A](06-ai-system-design.md#69-interview-qa) · [6.10 Code](06-ai-system-design.md#610-code) · [6.11 Build project](06-ai-system-design.md#611-build-project) · [Teaching notes](06-ai-system-design.md#teaching-notes)

### Topic 7: AI security
[7.1 Threat model](07-ai-security.md#71-threat-model) · [7.2 OWASP Top 10](07-ai-security.md#72-owasp-top-10-for-llm-applications) · [7.3 Key concepts](07-ai-security.md#73-key-concepts) · [7.4 Prompt injection](07-ai-security.md#74-prompt-injection) · [7.5 Jailbreaks](07-ai-security.md#75-jailbreaks-and-content-moderation) · [7.6 Protecting data](07-ai-security.md#76-protecting-data) · [7.7 Agents and MCP](07-ai-security.md#77-securing-agents-and-mcp) · [7.8 Poisoning](07-ai-security.md#78-poisoning-and-supply-chain) · [7.9 Red teaming](07-ai-security.md#79-red-teaming-monitoring-and-audit) · [7.10 Read and watch](07-ai-security.md#710-read-and-watch) · [7.11 Interview Q&A](07-ai-security.md#711-interview-qa) · [7.12 Code](07-ai-security.md#712-code) · [7.13 Build project](07-ai-security.md#713-build-project) · [Teaching notes](07-ai-security.md#teaching-notes)

### Topic 8: Deployment
[8.1 API or self-hosting](08-deployment.md#81-api-or-self-hosting) · [8.2 Serving stack](08-deployment.md#82-serving-stack) · [8.3 Key concepts](08-deployment.md#83-key-concepts) · [8.4 GPU memory](08-deployment.md#84-gpu-memory-and-the-formulas-behind-it) · [8.5 Inference optimizations](08-deployment.md#85-inference-optimizations) · [8.6 Engines and platforms](08-deployment.md#86-serving-engines-and-platforms) · [8.7 Scaling](08-deployment.md#87-scaling-autoscaling-cold-starts-regions) · [8.8 Releases](08-deployment.md#88-releasing-models-safely) · [8.9 Monitoring](08-deployment.md#89-monitoring) · [8.10 Read and watch](08-deployment.md#810-read-and-watch) · [8.11 Interview Q&A](08-deployment.md#811-interview-qa) · [8.12 Code](08-deployment.md#812-code) · [8.13 Build project](08-deployment.md#813-build-project) · [Teaching notes](08-deployment.md#teaching-notes)

### Topic 9: Fine-tuning
[9.1 Prompting, RAG or fine-tuning](09-fine-tuning.md#91-prompting-rag-or-fine-tuning) · [9.2 Methods](09-fine-tuning.md#92-the-fine-tuning-methods) · [9.3 Key concepts](09-fine-tuning.md#93-key-concepts) · [9.4 LoRA and QLoRA](09-fine-tuning.md#94-lora-and-qlora) · [9.5 Data](09-fine-tuning.md#95-data-including-synthetic-data) · [9.6 Preference tuning](09-fine-tuning.md#96-preference-tuning-rlhf-dpo-and-related-methods) · [9.7 Evaluating and serving](09-fine-tuning.md#97-evaluating-and-serving-a-fine-tuned-model) · [9.8 AI that helps build AI](09-fine-tuning.md#98-ai-that-helps-build-ai) · [9.9 RL environments](09-fine-tuning.md#99-rl-environments) · [9.10 Read and watch](09-fine-tuning.md#910-read-and-watch) · [9.11 Interview Q&A](09-fine-tuning.md#911-interview-qa) · [9.12 Code](09-fine-tuning.md#912-code) · [9.13 Build project](09-fine-tuning.md#913-build-project) · [Teaching notes](09-fine-tuning.md#teaching-notes)

### Topic 10: Backend
[10.1 Request path](10-backend.md#101-the-request-path-of-an-ai-service) · [10.2 Key concepts](10-backend.md#102-key-concepts) · [10.3 API design](10-backend.md#103-api-design) · [10.4 Auth](10-backend.md#104-authentication-and-authorization) · [10.5 Postgres and indexes](10-backend.md#105-postgres-sql-and-indexes) · [10.6 Redis](10-backend.md#106-caching-with-redis) · [10.7 Queues and webhooks](10-backend.md#107-queues-background-jobs-and-webhooks) · [10.8 Rate limits and retries](10-backend.md#108-rate-limits-timeouts-retries-and-load-balancing) · [10.9 SSE and WebSockets](10-backend.md#109-streaming-sse-and-websockets) · [10.10 Docker and CI/CD](10-backend.md#1010-docker-cicd-logs-and-metrics) · [10.11 Read and watch](10-backend.md#1011-read-and-watch) · [10.12 Interview Q&A](10-backend.md#1012-interview-qa) · [10.13 Code](10-backend.md#1013-code) · [10.14 Build project](10-backend.md#1014-build-project) · [Teaching notes](10-backend.md#teaching-notes)

### Topic 11: Frameworks
[11.1 Do you need one?](11-frameworks.md#111-do-you-need-a-framework) · [11.2 Landscape](11-frameworks.md#112-the-landscape-by-layer) · [11.3 Key concepts](11-frameworks.md#113-key-concepts) · [11.4 LangChain and LangGraph](11-frameworks.md#114-langchain-and-langgraph) · [11.5 LlamaIndex and Haystack](11-frameworks.md#115-llamaindex-and-haystack) · [11.6 Agent SDKs](11-frameworks.md#116-agent-sdks-and-multi-agent-frameworks) · [11.7 DSPy](11-frameworks.md#117-dspy-and-prompt-optimization) · [11.8 Models and vector stores](11-frameworks.md#118-models-serving-and-vector-stores) · [11.9 Observability and protocols](11-frameworks.md#119-observability-and-protocols) · [11.10 Choosing](11-frameworks.md#1110-choosing-a-framework) · [11.11 Read and watch](11-frameworks.md#1111-read-and-watch) · [11.12 Interview Q&A](11-frameworks.md#1112-interview-qa) · [11.13 Code](11-frameworks.md#1113-code) · [11.14 Build project](11-frameworks.md#1114-build-project) · [Teaching notes](11-frameworks.md#teaching-notes)

### Topic 12: Interpretability
[12.1 What it is for](12-interpretability.md#121-what-interpretability-is-for) · [12.2 Key concepts](12-interpretability.md#122-key-concepts) · [12.3 Tabular models](12-interpretability.md#123-explaining-tabular-models) · [12.4 Attribution and attention](12-interpretability.md#124-attribution-and-attention-in-neural-networks) · [12.5 Probes and steering](12-interpretability.md#125-probes-and-steering-vectors) · [12.6 Mechanistic interpretability](12-interpretability.md#126-mechanistic-interpretability) · [12.7 Chain of thought](12-interpretability.md#127-chain-of-thought-and-self-reports) · [12.8 In practice, 2023–2026](12-interpretability.md#128-interpretability-in-practice-20232026) · [12.9 Read and watch](12-interpretability.md#129-read-and-watch) · [12.10 Interview Q&A](12-interpretability.md#1210-interview-qa) · [12.11 Code](12-interpretability.md#1211-code) · [12.12 Build project](12-interpretability.md#1212-build-project) · [Teaching notes](12-interpretability.md#teaching-notes)

## How to use this guide

The [study guide](STUDY_GUIDE.md) has the full plan. The short version, for each topic:

1. Watch the video marked "Watch this first", then read the overview and the Key concepts table.
2. Work through the formulas (where the topic has them) and the core videos listed in the study guide.
3. Run the code, change one parameter, and predict the output before you run it again.
4. Answer each interview question out loud before opening it, and mark the ones you missed.
5. Do 10–15 questions from the topic's "Practice questions online" table.
6. Finish with the build project.
7. Do the three exercises in the topic's Teaching notes, then answer its three check questions out loud.

Every topic's "Read and watch" section has four parts after the papers and docs: **Videos** (with length and year), **MOOCs (full online courses)** (university and platform courses with a syllabus; where a course, certificate or Coursera enrolment costs money, the entry says so; checked on 14 Dec 2026), **Courses, repositories and interactive tools** (all free; where a certificate costs money, the entry says so) and **Practice questions online** (with where the answers are, and whether they are behind a paywall). All links were checked on 13 Dec 2026.

## Running the code

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd code/01_llm_basics && pytest -q   # schema field order
cd ../02_rag && python hybrid_eval.py && pytest -q   # chunking tests
cd ../03_agents && pytest -q         # side effects, compaction and memory, robots.txt, bot verification, MCP server (needs mcp)
cd ../04_evals && pytest -q          # regression gate on the topic 2 retriever, estimating a policy from logs
cd ../05_patterns && pytest -q      # agent cache cost
cd ../06_system_design && pytest -q # gateway tests
cd ../07_security && pytest -q      # security regression tests
cd ../08_deployment && pytest -q    # deployment calculators, simulations, energy and pinning (the GPT-2 test is skipped if GPT-2 is not cached)
cd ../09_finetuning && pytest -q    # LoRA, NF4, data, DPO, distillation detection, self-improvement loops
cd ../10_backend && pytest -q       # notes API, queue, webhooks, load balancing
pip install -r ../11_frameworks/requirements.txt   # pinned framework versions (use a separate venv)
cd ../11_frameworks && pytest -q   # LangGraph, DBOS and Temporal crash/resume, Agents SDK, chunking vs embedder, DSPy
cd ../12_interpretability && pytest -q   # Shapley, superposition, SAEs, GPT-2 lens, patching, induction heads
```

Scripts that call a model use the Anthropic SDK and need `ANTHROPIC_API_KEY` set. Each topic file says which samples were run and which were only syntax-checked. On 26 Dec 2026, 177 of the 188 tests passed in one Python environment that lacked the `mcp` package (topics 1 to 10 and 12); 4 more need GPT-2 small, which was not cached that day, and last passed on 20 Dec. The MCP server test, `code/03_agents/test_mcp_client.py`, passed with `mcp` 2.4.0 from `requirements.txt` in a separate virtual environment. Topic 11's 6 tests need the framework versions in `code/11_frameworks/requirements.txt`, also in a separate virtual environment; on 20 Dec 2026 the first 4 passed there and with the latest releases, and on 23 Dec 2026 they passed again after the guide's text changed; on 21 Dec 2026 all 6 passed, including the DBOS and Temporal crash tests (the Temporal test downloads the Temporal dev server on its first run). The [study guide](STUDY_GUIDE.md#setup-and-costs) lists which samples need an API key, a GPU, Postgres, Redis or Docker.

## Repository layout

```text
.
├── README.md                          this file
├── STUDY_GUIDE.md                     study plans, topic order, videos, projects, revision
├── 01-llm-basics.md
├── 02-rag-and-retrieval-metrics.md
├── 03-ai-agents-memory-and-mcp.md
├── 04-evals.md
├── 05-design-patterns.md
├── 06-ai-system-design.md
├── 07-ai-security.md
├── 08-deployment.md
├── 09-fine-tuning.md
├── 10-backend.md
├── 11-frameworks.md
├── 12-interpretability.md
├── study-guides/                      one page per topic: what to do in each session, with tick boxes
├── case-studies.md                    12 published AI systems, with claims and gaps
├── code/
│   ├── 01_llm_basics/                 BPE, attention, sampling, KV cache, structured output
│   ├── 02_rag/                        chunking (incl. heading-aware), BM25, HNSW, hybrid + rerank eval, citations, pgvector
│   ├── 03_agents/                     agent loop with guards, MCP server + client, memory, LangGraph approval, robots.txt, web agent, bot verification, idempotent retries, sagas and stale approvals, compaction and stale memory
│   ├── 04_evals/                      eval statistics, LLM judge + calibration, pytest regression gate, agent eval, estimating a policy from logs
│   ├── 05_patterns/                   semantic cache, guardrails, OpenTelemetry tracing, feedback loop
│   ├── 06_system_design/              capacity and cost calculator, LLM gateway + tests, router evaluation
│   ├── 07_security/                   prompt-injection lab, RAG access control, security tests
│   ├── 08_deployment/                 GPU memory, batching, quantization, speculative decoding, cost, canary, energy, model pinning
│   ├── 09_finetuning/                 synthetic data, LoRA and QLoRA from scratch, DPO, memory, distillation detection, AI-builds-AI loops, RL environment and GRPO, tests
│   ├── 10_backend/                    notes API (JWT, cache, idempotency, SSE), SQL demo, job queue, webhooks, load balancing, Dockerfile, CI
│   ├── 11_frameworks/                 RAG in 3 frameworks, LangGraph/DBOS/Temporal crash and resume, Agents SDK, DSPy, overhead
│   └── 12_interpretability/           exact Shapley, superposition, SAEs, GPT-2 logit lens, IG, patching, induction heads, probes, steering, CoT test
└── requirements.txt
```
