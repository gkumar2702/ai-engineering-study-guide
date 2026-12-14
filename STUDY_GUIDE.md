# Study guide

This file is the plan for working through the repository. It says what order to study the topics in, how to spend a week on one topic, which videos to watch first and which to save for later, how the build projects connect, and how to revise before interviews.

## Contents

- [What the repository contains](#what-the-repository-contains)
- [Choose a plan](#choose-a-plan)
- [Topic order](#topic-order)
- [How to study one topic](#how-to-study-one-topic)
- [12-week plan](#12-week-plan)
- [6-week plan](#6-week-plan)
- [2-week revision plan](#2-week-revision-plan)
- [Videos: core and optional](#videos-core-and-optional)
- [Build projects](#build-projects)
- [Coding practice](#coding-practice)
- [Interview rounds and where each is covered](#interview-rounds-and-where-each-is-covered)
- [Revision and mock interviews](#revision-and-mock-interviews)
- [Setup and costs](#setup-and-costs)
- [Progress checklist](#progress-checklist)

## What the repository contains

| | Total | Where |
| --- | --- | --- |
| Topics | 11 | `01-llm-basics.md` to `11-frameworks.md` |
| Key concepts | 271 | the "Key concepts" table in each topic |
| Interview questions with model answers | 265 | the "Interview Q&A" section; click a question to show its answer |
| Code samples | 61, with 85 tests | `code/`, explained in each topic's "Code" section |
| Videos | 95, about 70 hours | "Read and watch" → "Videos" in each topic |
| MOOCs (full online courses) | 3–6 per topic | "Read and watch" → "MOOCs (full online courses)" |
| Build projects | 11 | the last section of each topic |
| Online practice sets | 3–6 per topic | "Read and watch" → "Practice questions online" |

Each topic file has the same structure:

1. An overview (a request flow, pipeline, threat model or decision guide), a **Key concepts** table, and in topics 1, 2, 4, 6 and 8 the **formulas** you should be able to derive.
2. **Read and watch**: papers and docs, then free videos, MOOCs, courses, repositories and online practice questions.
3. **Interview Q&A**: 21–25 questions with model answers.
4. **Code**: runnable samples with their real output, and tests.
5. **Build project**: a larger project to do on your own.

## Choose a plan

| Plan | Time | For | What you skip |
| --- | --- | --- | --- |
| [12 weeks](#12-week-plan) | 10–12 hours a week | Learning the material properly, with a portfolio of projects at the end | Nothing; optional videos are marked |
| [6 weeks](#6-week-plan) | 15–18 hours a week | You know some of the topics already | Most build projects and long videos |
| [2 weeks](#2-week-revision-plan) | 3–4 hours a day | An interview is close and you have studied before | Build projects, most videos, most code |

If you are not sure, take the 12-week plan and move faster through the topics you already know. To check whether you know a topic, answer its first five interview questions out loud without opening them. If you can answer four, use the faster loop for that topic.

## Topic order

Topics 1 to 3 are the base. After that the order matters less. Each arrow points from a topic to a later one that relies on it.

```mermaid
flowchart LR
    T1[1 LLM basics] --> T2[2 RAG]
    T1 --> T3[3 Agents and MCP]
    T2 --> T4[4 Evals]
    T2 --> T5[5 Design patterns]
    T4 --> T5
    T5 --> T6[6 AI system design]
    T2 --> T7[7 Security]
    T3 --> T7
    T1 --> T8[8 Deployment]
    T6 --> T8
    T4 --> T9[9 Fine-tuning]
    T8 --> T9
    T6 --> T10[10 Backend]
    T2 --> T11[11 Frameworks]
    T3 --> T11
    T10 --> T11
```

Two changes to the order are reasonable:

- If you have not built web services before, do **topic 10 (backend) after topic 2**. Topics 6, 8 and 11 assume you know APIs, queues, caching and rate limits.
- If your target role is about training models rather than building applications, do **topic 9 (fine-tuning) after topic 4** and topic 8 after it.

## How to study one topic

One topic takes about one week at 10–12 hours. Split it into six sessions:

| Session | Time | What to do |
| --- | --- | --- |
| 1. Concepts | 2 h | Watch the video marked "Watch this first". Read the overview and the Key concepts table. Write down every term you cannot explain in one sentence. |
| 2. Depth and core videos | 2 h | Work through the formulas by hand if the topic has them; otherwise reread the longest section after Key concepts. Watch the [core videos](#videos-core-and-optional) for the topic. Check off the terms from session 1. |
| 3. Code | 2 h | Run each script in the topic's `code/` folder and compare your output with the output in the doc. Change one parameter, predict the result, then run it again. Run `pytest -q` where the folder has tests. |
| 4. Interview questions | 1.5 h | Answer every question in the Q&A section out loud before opening it, then compare with the model answer. Mark each question: answered well, partly, or not at all. |
| 5. Practice online | 1 h | Do 10–15 questions from the "Practice questions online" table, starting with the sets whose answers are in the repository. Do the matching [coding challenge](#coding-practice) if the topic has one. |
| 6. Build project | 3–4 h | Start the build project. Finish it the following week if needed. |

Rules that apply to every session:

- Answer before you read. Reading a model answer you could not produce teaches less than trying and failing first.
- Keep a list of questions you marked "partly" or "not at all". That list is what you revise from (see [revision](#revision-and-mock-interviews)).
- Read at least the first two papers or docs in each topic's "Read and watch" list. The videos explain; the papers and docs are what interviewers expect you to have read.

## 12-week plan

One topic a week, then a week of revision and mock interviews. The checkpoint questions come from each topic's Q&A section: by the end of the week you should be able to answer them without notes.

| Week | Topic | Watch first | Build project | Checkpoint questions |
| --- | --- | --- | --- | --- |
| 1 | [1. LLM basics](01-llm-basics.md) | [3Blue1Brown: LLMs explained briefly](https://www.youtube.com/watch?v=LPZh9BOjkQs) (8 min) | Streaming CLI chatbot with a token counter | Q2 (one decoding step), Q10 (KV cache), Q11 (prefill vs decode), Q20 (cost estimate) |
| 2 | [2. RAG and retrieval metrics](02-rag-and-retrieval-metrics.md) | [IBM: What is RAG?](https://www.youtube.com/watch?v=T-D1OfcDW1M) (7 min) | Chat with your PDFs, with citations | Q2 (RAG over 10,000 PDFs), Q8 (hybrid search), Q14 (compute the metrics), Q15 (debug a wrong answer) |
| 3 | [3. Agents, memory and MCP](03-ai-agents-memory-and-mcp.md) | [ByteByteGo: What are AI agents really about?](https://www.youtube.com/watch?v=eHEHE2fpnWQ) (5 min) | An agent that books a meeting through a calendar tool | Q1 (agent vs workflow), Q2 (loop and stop conditions), Q9 (MCP), Q23 (support agent design) |
| 4 | [4. Evals](04-evals.md) | [Hamel Husain: AI eval concepts in 15 minutes](https://www.youtube.com/watch?v=3rlYBCDK0K4) (14 min) | An eval suite for the week 2 app | Q3 (error analysis), Q9 (trusting a judge), Q16 (pass@k and pass^k), Q18 (82% vs 79%) |
| 5 | [5. Design patterns](05-design-patterns.md) | [Eugene Yan: Building blocks for LLM systems](https://www.youtube.com/watch?v=LzeC1AQ-U5o) (17 min) | Add caching, guardrails, tracing and feedback to the week 2 app | Q1 (the patterns), Q5 (semantic cache), Q9 (guardrails), Q21 (debug a wrong answer from yesterday) |
| 6 | [6. AI system design](06-ai-system-design.md) | [ByteByteGo: How ChatGPT works](https://www.youtube.com/watch?v=bSvTVREwSNw) (8 min) | A mini LLM gateway as an HTTP service | Q1 (approach), Q2 (daily cost), Q10 (provider outage), Q23 (support assistant at 2M requests a day) |
| 7 | [7. AI security](07-ai-security.md) | [IBM: What is a prompt injection attack?](https://www.youtube.com/watch?v=jrHRe9lSqqA) (11 min) | Break your own agent, then guard it | Q1 (prompt injection), Q3 (lethal trifecta), Q4 (email assistant), Q11 (RAG access control) |
| 8 | [8. Deployment](08-deployment.md) | [IBM: What is vLLM?](https://www.youtube.com/watch?v=McLdlg5Gc9s) (5 min) | Serve an open model and measure cost per 1,000 requests | Q1 (self-host or API), Q5 (GPU memory for 8B), Q8 (continuous batching), Q19 (canary release) |
| 9 | [9. Fine-tuning](09-fine-tuning.md) | [Edward Hu: What is LoRA](https://www.youtube.com/watch?v=DhRoTONcyZE) (7 min) | Fine-tune a small model for one task and compare with prompting | Q1 (when to fine-tune), Q5 (LoRA), Q10 (memory for 8B), Q17 (DPO) |
| 10 | [10. Backend](10-backend.md) | [Hussein Nasser: The journey of an HTTP request](https://www.youtube.com/watch?v=K2qV6VpfR7I) (37 min) | Notes and Q&A API with login, cache, job queue and streaming | Q3 (safe retries for payments), Q12 (isolation and lost updates), Q16 (500 PDF uploads), Q20 (rate limiter) |
| 11 | [11. Frameworks](11-frameworks.md) | [OpenAI: Build Hour, Agents SDK](https://www.youtube.com/watch?v=tK32trvj_b4) (48 min) or the [Claude Agent SDK workshop](https://www.youtube.com/watch?v=TqC1qOfiVcQ), whichever SDK you will use | The same document Q&A agent, with and without a framework | Q1 (framework or plain code), Q7 (checkpointing and crashes), Q16 (agent SDKs compared), Q25 (stack design) |
| 12 | Revision | | Finish one unfinished project | [Mock interviews](#revision-and-mock-interviews) on three days; revise every question marked "partly" or "not at all" |

## 6-week plan

Two topics a week. Do the sessions from [How to study one topic](#how-to-study-one-topic) for each topic, but watch only the "Watch this first" video and one core video, and build only three projects.

| Week | Topics | Build |
| --- | --- | --- |
| 1 | 1 LLM basics, 2 RAG | Chat with your PDFs (topic 2) |
| 2 | 3 Agents, 4 Evals | Eval suite for the PDF app (topic 4) |
| 3 | 5 Design patterns, 6 System design | Mini LLM gateway (topic 6) |
| 4 | 7 Security, 8 Deployment | Read the two build projects and write down how you would do them |
| 5 | 9 Fine-tuning, 10 Backend | Read the two build projects and write down how you would do them |
| 6 | 11 Frameworks, revision | Two [mock interviews](#revision-and-mock-interviews) |

## 2-week revision plan

For when an interview is close. About 3–4 hours a day. Each topic day has the same steps:

1. Watch the topic's "Watch this first" video (5–37 min).
2. Read the Key concepts table and the formulas.
3. Answer every interview question out loud before opening it. Mark the ones you missed.
4. Do 10 questions from the first practice set in the topic's "Practice questions online" table.
5. If the topic has a [coding challenge](#coding-practice), implement one.

| Day | Plan |
| --- | --- |
| 1 | Topic 1, LLM basics |
| 2 | Topic 2, RAG |
| 3 | Topic 3, Agents and MCP |
| 4 | Topic 4, Evals |
| 5 | Topic 5, Design patterns |
| 6 | Topic 6, System design. Also read one worked case study from the [AI system design case studies](https://github.com/aishwaryanr/awesome-generative-ai-guide/tree/main/interview_prep/system-design) |
| 7 | Mock interview 1, then revise the questions you marked on days 1–6 |
| 8 | Topic 7, Security |
| 9 | Topic 8, Deployment |
| 10 | Topic 9, Fine-tuning |
| 11 | Topic 10, Backend |
| 12 | Topic 11, Frameworks |
| 13 | System design practice: two design questions from the list in [revision](#revision-and-mock-interviews), 45 minutes each, out loud, with a diagram |
| 14 | Mock interview 2; the [numeric questions](#revision-and-mock-interviews) once more |

## Videos: core and optional

Each topic lists 6–12 videos. Watch the core ones during the topic week; save the optional ones for when you want more depth. Lengths are rounded.

| Topic | Core (about 1–2 hours) | Optional deep dives |
| --- | --- | --- |
| 1 | 3Blue1Brown chapters 5 and 6 (53 min); Karpathy, Intro to LLMs (1 h) | Karpathy, Deep Dive into LLMs (3.5 h); Let's build GPT (2 h); Stanford CS336 playlist |
| 2 | IBM, What is RAG (7 min); IBM, What is a vector database (8 min); Jerry Liu, production RAG (19 min); a few parts of RAG From Scratch | Daniel Bourke, local RAG from scratch (5.7 h); Stanford CS25 on retrieval (1.3 h) |
| 3 | ByteByteGo (5 min); Barry Zhang, effective agents (15 min); Andrew Ng, agentic workflows (13 min); IBM, What is MCP (4 min) | Anthropic's MCP workshop (1.7 h); the Berkeley agent MOOCs (in the topic's MOOCs table) |
| 4 | Hamel Husain: concepts (14 min), error analysis (12 min), common mistakes (28 min); IBM, LLM as a judge (6 min) | Lenny's Podcast on evals (1.8 h); Stanford CS336 evaluation lecture (1.3 h) |
| 5 | Eugene Yan (17 min); IBM, prompt caching (9 min); Gaurav Sen, caching interview question (6 min) | Chip Huyen, LLMs in production (35 min); NeMo Guardrails (21 min); Langfuse tracing (11 min) |
| 6 | ByteByteGo, How ChatGPT works (8 min); Exponent mock interview (35 min); DataInterview, design a RAG system (11 min); continuous batching (4 min) | Inference at scale workshop (1.5 h); Stanford CS336 inference lecture (1.4 h) |
| 7 | IBM, prompt injection (11 min); Simon Willison (12 min); IBM, securing agents (10 min) | Johann Rehberger at Black Hat (39 min); Anthropic on jailbreaks (1.2 h); Microsoft AI Red Teaming 101 (1.3 h) |
| 8 | IBM, vLLM (5 min); IBM, speculative decoding (10 min); GPTQ vs GGUF vs AWQ (16 min) | Umar Jamil, quantization with PyTorch (51 min) |
| 9 | Edward Hu, LoRA (7 min); LoRA and QLoRA explained (15 min); StatQuest, RLHF (18 min); Luis Serrano, DPO (21 min) | Umar Jamil on LoRA and DPO (1.3 h together); Stanford CS234 DPO lecture (1.3 h) |
| 10 | Hussein Nasser, HTTP request (37 min); ByteByteGo, rate limiter (8 min); SSE vs WebSockets (6 min); Arpit Bhayani, idempotency keys (17 min) | Docker crash course (1.1 h); Redis deep dive (31 min); message queues (27 min) |
| 11 | The SDK video for the framework you will use (48 min–1.9 h); Connor Shorten, DSPy (54 min) | freeCodeCamp LangGraph course (3.2 h); LangChain v1 crash course (2.5 h) |

## Build projects

Five build projects extend an earlier one: the evals, patterns, security, fine-tuning and frameworks projects reuse the PDF app, the backend or the gateway. Keep all projects in one repository with a README per project that states what you measured.

| # | Project | Builds on | Needs |
| --- | --- | --- | --- |
| 1 | Streaming CLI chatbot with a token counter and prompt caching | | API key |
| 2 | Chat with your PDFs, with citations and a 50-question test set | | API key; Postgres with pgvector or Chroma |
| 3 | Agent that books meetings through a calendar tool, wrapped as an MCP server | `code/03_agents/agent_loop.py` | API key |
| 4 | Eval suite: error analysis, golden set, graders, a CI gate | 2 | API key for the judge |
| 5 | Prompt caching, semantic cache, guardrails, tracing and feedback | 2, 4 | API key |
| 6 | Mini LLM gateway: routing, fallbacks, rate limits, SSE, Redis | `code/06_system_design/gateway.py` | API key; Redis |
| 7 | Break your own agent with 20+ attacks, then add defences and measure again | 2 or 3 | API key |
| 8 | Serve an open model with vLLM and measure cost per 1,000 requests | | A rented GPU for a few hours |
| 9 | Fine-tune a small model for one task and compare with prompting | A task from an earlier project, such as routing from 6 | A GPU (rented or free Colab) |
| 10 | Notes and Q&A API: Postgres, refresh tokens, OAuth, job queue, pgvector, SSE | `code/10_backend/app.py` | Docker |
| 11 | The same document Q&A agent with and without a framework | 2, 10 | API key; Postgres |

If you only have time for three, build **2, 4 and 6**. They cover retrieval, evaluation and system design, which appear in most AI engineering interviews, and you can describe the numbers you measured.

## Coding practice

Some interviews ask you to implement a component from scratch. The [coding challenges](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/12-coding-challenges) in AI-Engineer-Interview-Questions use NumPy and the standard library only, and each file has a problem statement, tests and a reference solution. Read only the problem, close the file, give yourself 30–45 minutes, then run the tests.

| Topic | Challenges | Compare with this repository's code |
| --- | --- | --- |
| 1 | attention, BPE tokenizer, sampling, positional encodings, layer norm and softmax, KV cache, mini GPT forward pass, constrained JSON decoding | `code/01_llm_basics/` |
| 2 | semantic search for RAG, text chunking, hybrid search and reranking, eval metrics | `code/02_rag/` |
| 3 | agent loop | `code/03_agents/agent_loop.py` |
| 5 | semantic cache | `code/05_patterns/semantic_cache.py` |
| 8 | KV cache, speculative decoding, beam search | `code/08_deployment/` |
| 9 | LoRA adapter | `code/09_finetuning/finetune.py` |
| 10 | rate limiter and retry, streaming parser | `code/10_backend/app.py` |

For SQL, do [PostgreSQL Exercises](https://pgexercises.com/) during week 10.

## Interview rounds and where each is covered

| Round | What it tests | Topics | Extra practice |
| --- | --- | --- | --- |
| LLM fundamentals | How models work, decoding, training stages, cost | 1, 9, 8 | Topic 1 and 9 practice sets |
| RAG and retrieval | Chunking, embeddings, indexes, hybrid search, metrics | 2, 4 | KalyanKS RAG hub |
| Agents | Agent loops, tools, memory, MCP, safety | 3, 7, 11 | Topic 3 practice sets |
| AI system design | Requirements, estimates, architecture, reliability, cost | 6, 5, 8, 10 | The two case-study repositories in topic 6 |
| Evals | Error analysis, judges, statistics, CI | 4 | Topic 4 practice sets |
| Coding | Implement a component, or build a small service | Code in every topic | [Coding practice](#coding-practice) |
| Backend and general system design | APIs, databases, caching, queues, rate limits | 10 | Hello Interview, System design in a hurry |
| Behavioural | Past projects, decisions, conflicts | Not covered | Use your build projects as examples: what you measured, what you changed, what you would do differently |

## Revision and mock interviews

**Spaced revision.** For every question you marked "partly" or "not at all", answer it again 3 days later, 10 days later and 30 days later. Drop it from the list after two good answers in a row. A spreadsheet with columns for topic, question number, date and result is enough.

**Numeric questions.** Interviewers often ask you to calculate something. Practise these until you can do them on paper without notes:

| Topic | Question |
| --- | --- |
| 1 | Q20: monthly cost of an LLM feature |
| 2 | Q14: Recall@3, Precision@3, RR and nDCG@5 for a given ranking |
| 4 | Q12: real pass rate behind a judge's 90%; Q16: pass@k and pass^k; Q18: is 82% vs 79% on 200 cases a real difference? |
| 6 | Q2: daily cost at 2 million requests; Q3: rate limits |
| 8 | Q2: self-hosting vs API cost; Q5: GPU memory to serve an 8B model |
| 9 | Q10: GPU memory to fine-tune an 8B model |

**Design questions.** For each, spend 45 minutes out loud with a diagram: requirements, estimates, architecture, then failure modes, evaluation and cost.

- Topic 2, Q2: a RAG system over 10,000 internal PDFs
- Topic 3, Q23: a customer-support agent that looks up orders and issues refunds
- Topic 6, Q23: a support assistant for 2 million requests a day
- Topic 6, Q24: a nightly pipeline that extracts fields from 500,000 contracts
- Topic 7, Q4: defending an email assistant against prompt injection
- Topic 10, Q16: a backend that indexes 500 uploaded PDFs
- Topic 11, Q25: the stack for a document Q&A agent with approval for actions

**Mock interview (90 minutes).** Do it with a friend, or record yourself and listen back.

1. 20 minutes: five random questions from three different topics. Pick the numbers with a random number generator, not by choice.
2. 45 minutes: one design question from the list above.
3. 25 minutes: one coding challenge.

Afterwards, write down every question where you hesitated and add it to the revision list.

## Setup and costs

Set up once, before week 1:

```bash
git clone git@github.com:gkumar2702/ai-engineering-study-guide.git && cd ai-engineering-study-guide
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...   # only for the samples and projects that call a model
```

Topic 11 pins framework versions in its own `code/11_frameworks/requirements.txt`; install those in a separate virtual environment.

| Needs | Topics |
| --- | --- |
| Nothing beyond `requirements.txt` | Most code samples in every topic. They use NumPy, small local models or scripted stand-ins for the LLM, so they run on a laptop without an API key. |
| An API key | 1.6.5, 2.7.6, 5.10.5, 6.10.5, 6.10.6, 7.12.4, and the real-model options in topics 3 and 4. Each makes a few short calls. |
| A Linux machine with a GPU | 8.12.8 (vLLM) and 9.10.6 (PEFT and TRL), and build projects 8 and 9. Renting one GPU for a few hours is enough. |
| Postgres, Redis or Docker | 2.7.7 (pgvector), the Dockerfile in topic 10, and build projects 2, 6, 10 and 11 |

Each topic's Code section states which samples were run and which need a key or a GPU. On 13 Dec 2026 all 85 tests passed (topics 4, 6, 7, 8, 9, 10 and 11).

## Progress checklist

Copy this list into your notes and tick items as you finish them.

| Topic | Concepts read | Code run | Q&A answered | Practice set | Build project |
| --- | --- | --- | --- | --- | --- |
| 1. LLM basics | ☐ | ☐ | ☐ 21 | ☐ | ☐ |
| 2. RAG | ☐ | ☐ | ☐ 22 | ☐ | ☐ |
| 3. Agents and MCP | ☐ | ☐ | ☐ 23 | ☐ | ☐ |
| 4. Evals | ☐ | ☐ | ☐ 25 | ☐ | ☐ |
| 5. Design patterns | ☐ | ☐ | ☐ 24 | ☐ | ☐ |
| 6. System design | ☐ | ☐ | ☐ 25 | ☐ | ☐ |
| 7. Security | ☐ | ☐ | ☐ 25 | ☐ | ☐ |
| 8. Deployment | ☐ | ☐ | ☐ 25 | ☐ | ☐ |
| 9. Fine-tuning | ☐ | ☐ | ☐ 25 | ☐ | ☐ |
| 10. Backend | ☐ | ☐ | ☐ 25 | ☐ | ☐ |
| 11. Frameworks | ☐ | ☐ | ☐ 25 | ☐ | ☐ |
