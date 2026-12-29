# Study guide

This file is the plan for working through the repository. It says what order to study the topics in, how to spend a week on one topic, which videos to watch first and which to save for later, which part of a MOOC to take each week, how the build projects connect, and how to revise before interviews.

## Contents

- [What the repository contains](#what-the-repository-contains)
- [Choose a plan](#choose-a-plan)
- [Topic order](#topic-order)
- [How to study one topic](#how-to-study-one-topic)
- [13-week plan](#13-week-plan)
- [Dated plan: 11 January to 11 April 2027](#dated-plan-11-january-to-11-april-2027)
- [6-week plan](#6-week-plan)
- [2-week revision plan](#2-week-revision-plan)
- [Videos: core and optional](#videos-core-and-optional)
- [MOOCs: weekly parts and full courses](#moocs-weekly-parts-and-full-courses)
- [Build projects](#build-projects)
- [Coding practice](#coding-practice)
- [Interview rounds and where each is covered](#interview-rounds-and-where-each-is-covered)
- [Revision and mock interviews](#revision-and-mock-interviews)
  - [Talking about AI trends](#talking-about-ai-trends)
- [Setup and costs](#setup-and-costs)
- [Progress checklist](#progress-checklist)

## What the repository contains

| | Total | Where |
| --- | --- | --- |
| Topics | 12 | `01-llm-basics.md` to `12-interpretability.md` |
| Key concepts | 314 | the "Key concepts" table in each topic |
| Interview questions with model answers | 360 | the "Interview Q&A" section; click a question to show its answer |
| Code samples | 93, with 188 tests | `code/`, explained in each topic's "Code" section |
| Weekly study guides | 12 | [study-guides/](study-guides/README.md): one page per topic, with tick boxes for each session |
| Case studies | 12 | [case-studies.md](case-studies.md): published AI systems, with 60-second answers |
| Videos | 114, about 84 hours | "Read and watch" → "Videos" in each topic |
| MOOCs (full online courses) | 3–6 per topic | "Read and watch" → "MOOCs (full online courses)" |
| Build projects | 12 | the last section of each topic |
| Online practice sets | 3–6 per topic | "Read and watch" → "Practice questions online" |

Each topic file has the same structure:

1. An overview (a request flow, pipeline, threat model or decision guide), a **Key concepts** table, and in topics 1, 2, 4, 6 and 8 the **formulas** you should be able to derive.
2. **Read and watch**: papers and docs, then free videos, MOOCs, courses, repositories and online practice questions.
3. **Interview Q&A**: 23–42 questions with model answers.
4. **Code**: runnable samples with their real output, and tests.
5. **Build project**: a larger project to do on your own.

## Choose a plan

| Plan | Time | For | What you skip |
| --- | --- | --- | --- |
| [13 weeks](#13-week-plan) | 12–14 hours a week, including about 2 hours for the week's MOOC part | Learning the material properly, with a portfolio of projects at the end | Nothing; optional videos and full MOOCs are marked |
| [6 weeks](#6-week-plan) | 15–18 hours a week | You know some of the topics already | Most build projects, long videos and MOOC parts for topics you know |
| [2 weeks](#2-week-revision-plan) | 3–4 hours a day | An interview is close and you have studied before | Build projects, MOOCs, most videos, most code |

For the 13-week plan with dates from 11 January 2027 and the Teaching notes built into each week, use the [dated plan](#dated-plan-11-january-to-11-april-2027).

If you are not sure, take the 13-week plan and move faster through the topics you already know. To check whether you know a topic, answer its first five interview questions out loud without opening them. If you can answer four, use the faster loop for that topic.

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
    T1 --> T12[12 Interpretability]
    T9 --> T12
```

Two changes to the order are reasonable:

- If you have not built web services before, do **topic 10 (backend) after topic 2**. Topics 6, 8 and 11 assume you know APIs, queues, caching and rate limits.
- If your target role is about training models rather than building applications, do **topic 9 (fine-tuning) after topic 4** and topic 8 after it.
- **Topic 12 (interpretability)** comes last because it uses ideas from topics 1 and 9. Data science roles that explain tabular models can read its section 12.3 at any point; research, applied scientist and AI safety roles should take all of it.

## How to study one topic

One topic takes about one week at 12–14 hours. Split it into seven sessions:

| Session | Time | What to do |
| --- | --- | --- |
| 1. Concepts | 2 h | Watch the video marked "Watch this first". Read the overview and the Key concepts table. Write down every term you cannot explain in one sentence. |
| 2. Depth and core videos | 2 h | Work through the formulas by hand if the topic has them; otherwise reread the longest section after Key concepts. Watch the [core videos](#videos-core-and-optional) for the topic. Check off the terms from session 1. |
| 3. MOOC part | 2 h | Take the topic's [MOOC part](#moocs-weekly-parts-and-full-courses). It comes after session 2 on purpose: the lectures then repeat and extend what you have read, so you can spend the time on what is new. Write down one thing the lecture explained differently from the topic file. |
| 4. Code | 2 h | Run each script in the topic's `code/` folder and compare your output with the output in the doc. Change one parameter, predict the result, then run it again. Run `pytest -q` where the folder has tests. |
| 5. Interview questions | 1.5 h | Answer every question in the Q&A section out loud before opening it, then compare with the model answer. Mark each question: answered well, partly, or not at all. |
| 6. Practice online | 1 h | Do 10–15 questions from the "Practice questions online" table, starting with the sets whose answers are in the repository. Do the matching [coding challenge](#coding-practice) if the topic has one. |
| 7. Build project | 3–4 h | Start the build project. Finish it the following week if needed. |

Rules that apply to every session:

- Answer before you read. Reading a model answer you could not produce teaches less than trying and failing first.
- Keep a list of questions you marked "partly" or "not at all". That list is what you revise from (see [revision](#revision-and-mock-interviews)).
- Read at least the first two papers or docs in each topic's "Read and watch" list. The videos explain; the papers and docs are what interviewers expect you to have read.

<a id="12-week-plan"></a>

## 13-week plan

One topic a week, then a week of revision and mock interviews. The checkpoint questions come from each topic's Q&A section: by the end of the week you should be able to answer them without notes.

| Week | Topic | Watch first | MOOC part (about 2 h) | Build project | Checkpoint questions |
| --- | --- | --- | --- | --- | --- |
| 1 | [1. LLM basics](01-llm-basics.md) | [3Blue1Brown: LLMs explained briefly](https://www.youtube.com/watch?v=LPZh9BOjkQs) (8 min) | CS224N: the transformers and pretraining lectures | Streaming CLI chatbot with a token counter | Q2 (one decoding step), Q10 (KV cache), Q11 (prefill vs decode), Q20 (cost estimate) |
| 2 | [2. RAG and retrieval metrics](02-rag-and-retrieval-metrics.md) | [IBM: What is RAG?](https://www.youtube.com/watch?v=T-D1OfcDW1M) (7 min) | LLM Zoomcamp module 1, part 1 (RAG) | Chat with your PDFs, with citations | Q2 (RAG over 10,000 PDFs), Q8 (hybrid search), Q14 (compute the metrics), Q15 (debug a wrong answer) |
| 3 | [3. Agents, memory and MCP](03-ai-agents-memory-and-mcp.md) | [ByteByteGo: What are AI agents really about?](https://www.youtube.com/watch?v=eHEHE2fpnWQ) (5 min) | Agentic AI (Andrew Ng) modules 1 and 3 | An agent that books a meeting through a calendar tool | Q1 (agent vs workflow), Q2 (loop and stop conditions), Q9 (MCP), Q23 (support agent design), Q26 (a well-behaved crawler) |
| 4 | [4. Evals](04-evals.md) | [Hamel Husain: AI eval concepts in 15 minutes](https://www.youtube.com/watch?v=3rlYBCDK0K4) (14 min) | LLM Zoomcamp module 4, part 2; Agentic AI module 4 | An eval suite for the week 2 app | Q3 (error analysis), Q9 (trusting a judge), Q16 (pass@k and pass^k), Q18 (82% vs 79%) |
| 5 | [5. Design patterns](05-design-patterns.md) | [Eugene Yan: Building blocks for LLM systems](https://www.youtube.com/watch?v=LzeC1AQ-U5o) (17 min) | Agentic AI modules 2 and 5 | Add caching, guardrails, tracing and feedback to the week 2 app | Q1 (the patterns), Q5 (semantic cache), Q9 (guardrails), Q21 (debug a wrong answer from yesterday) |
| 6 | [6. AI system design](06-ai-system-design.md) | [ByteByteGo: How ChatGPT works](https://www.youtube.com/watch?v=bSvTVREwSNw) (8 min) | CS 329S notes: deployment, and failures and monitoring | A mini LLM gateway as an HTTP service | Q1 (approach), Q2 (daily cost), Q10 (provider outage), Q23 (support assistant at 2M requests a day) |
| 7 | [7. AI security](07-ai-security.md) | [IBM: What is a prompt injection attack?](https://www.youtube.com/watch?v=jrHRe9lSqqA) (11 min) | Berkeley Understanding LLMs: Carlini on LLM security; Microsoft labs 1 and 6 | Break your own agent, then guard it | Q1 (prompt injection), Q3 (lethal trifecta), Q4 (email assistant), Q11 (RAG access control) |
| 8 | [8. Deployment](08-deployment.md) | [IBM: What is vLLM?](https://www.youtube.com/watch?v=McLdlg5Gc9s) (5 min) | MIT 6.5940 lectures 5 and 13 | Serve an open model and measure cost per 1,000 requests | Q1 (self-host or API), Q5 (Bedrock, API or self-host), Q6 (GPU memory for 8B), Q9 (continuous batching), Q20 (canary release) |
| 9 | [9. Fine-tuning](09-fine-tuning.md) | [Edward Hu: What is LoRA](https://www.youtube.com/watch?v=DhRoTONcyZE) (7 min) | Generative AI with LLMs (fine-tuning and RLHF), or HF Deep RL unit 8 part 1 | Fine-tune a small model for one task and compare with prompting | Q1 (when to fine-tune), Q5 (LoRA), Q10 (memory for 8B), Q17 (DPO) |
| 10 | [10. Backend](10-backend.md) | [Hussein Nasser: The journey of an HTTP request](https://www.youtube.com/watch?v=K2qV6VpfR7I) (37 min) | CS50 SQL lecture 5, Optimizing | Notes and Q&A API with login, cache, job queue and streaming | Q3 (safe retries for payments), Q12 (isolation and lost updates), Q16 (500 PDF uploads), Q20 (rate limiter) |
| 11 | [11. Frameworks](11-frameworks.md) | [OpenAI: Build Hour, Agents SDK](https://www.youtube.com/watch?v=tK32trvj_b4) (48 min) or the [Claude Agent SDK workshop](https://www.youtube.com/watch?v=TqC1qOfiVcQ), whichever SDK you will use | Berkeley LLM Agents, Fall 2024: the framework lecture you need | The same document Q&A agent, with and without a framework | Q1 (framework or plain code), Q7 (checkpointing and crashes), Q16 (agent SDKs compared), Q25 (stack design) |
| 12 | [12. Interpretability](12-interpretability.md) | [Anthropic: What is interpretability?](https://www.youtube.com/watch?v=TxhhMTOTMDg) (4 min) | Kaggle Learn: Machine Learning Explainability, then the first ARENA chapter 1 notebook (TransformerLens and induction heads) | Find and test a mechanism in an open model, then use it | Q3 (what a probe shows), Q7 (SHAP vs permutation importance), Q17 (activation patching), Q21 (sparse autoencoders), Q24 (CoT faithfulness) |
| 13 | Revision | | Plan one [full course](#after-the-13-weeks-one-full-course) to take next | Finish one unfinished project | [Mock interviews](#revision-and-mock-interviews) on three days; revise every question marked "partly" or "not at all" |

For dates, see the [dated plan](#dated-plan-11-january-to-11-april-2027) below, which starts on 11 January 2027. In it, the free Kaggle and Google [5-Day AI Evaluation Intensive](https://www.kaggle.com/competitions/5-day-ai-evaluation-intensive-course-with-google/overview) (25–29 January 2027) falls in week 3. If you start on another date, check whether the intensive's material is still online as a self-paced Kaggle guide, as earlier intensives' was.

## Dated plan: 11 January to 11 April 2027

The [13-week plan](#13-week-plan) with dates, for interview preparation, starting on Monday 11 January 2027. Each topic now ends with a Teaching notes section and two questions added in the 20 Dec 2026 review; this plan builds both into the week. For a page of tick boxes for each week, use the [weekly study guides](study-guides/README.md).

### Weekly routine

The seven sessions from [How to study one topic](#how-to-study-one-topic), with the Teaching notes added. About 14 hours a week.

| Session | Time | What to do |
| --- | --- | --- |
| 1. Concepts | 2 h | Before reading anything, cover the "What is true" column of the topic's **Common misconceptions** table and say whether each belief is right and why. Then do session 1 as written. Check your answers at the end of session 2. |
| 2. Depth and core videos | 1.5 h | Read **The hardest idea, explained** first, then the longest section after Key concepts, then the core videos. |
| 3. MOOC part | 2 h | As written. |
| 4. Code and exercises | 2.5 h | Run the scripts and tests (1.5 h). Then do Teaching notes **exercises 1 and 2** (1 h): write your answer or prediction down before you open the answer or run the changed script. |
| 5. Interview questions | 1.5 h | Start with the week's checkpoint questions and the two new questions in the table below, then the rest. Mark each one: well, partly, not at all. |
| 6. Revision and practice | 1 h | 30 min: answer again last week's "partly" and "not at all" questions, and any that are due under [spaced revision](#revision-and-mock-interviews). 30 min: 8–10 questions from the topic's practice sets. |
| 7. Build project | 3 h | Build the smallest version that works and measure one thing. Finish the rest in week 13 if needed. |
| 8. Close the week | 0.5 h | Answer **exercise 3** (design) out loud in 15 minutes, then the three **How to check understanding** questions. Record yourself. Any you can't answer go on the revision list. |

### Weeks

Reading a [case study](case-studies.md) takes the place of the 30-minute practice set in session 6, so the weekly hours don't change.

| Week | Dates | Topic | New questions (added 20–23 Dec 2026) | Design exercise for session 8 | Also this week |
| --- | --- | --- | --- | --- | --- |
| 1 | 11–17 Jan | [1. LLM basics](01-llm-basics.md#teaching-notes) | Q22 perplexity; Q23 scaling laws; Q24 JSON output and reasoning | An audit wants identical answers | Do the [setup](#setup-and-costs) before Monday (1 h) |
| 2 | 18–24 Jan | [2. RAG and retrieval metrics](02-rag-and-retrieval-metrics.md#teaching-notes) | Q23 building a retrieval eval set; Q24 fine-tuning embeddings or rerankers | An HR policy assistant | Register for the Kaggle intensive (needs a phone-verified Kaggle account). Case study: [Notion](case-studies.md#notion-cheaper-vector-search) |
| 3 | 25–31 Jan | [3. Agents, memory and MCP](03-ai-agents-memory-and-mcp.md#teaching-notes) | Q38 testing for context rot; Q29 MCP's stateless 2026-07-28 revision; Q30 testing agents with real side effects; Q31–Q34 actions with side effects, with [3.9.9](03-ai-agents-memory-and-mcp.md#399-sagas-stale-approvals-unknown-outcomes-and-races) | An analytics agent over the data warehouse | The [5-Day AI Evaluation Intensive](https://www.kaggle.com/competitions/5-day-ai-evaluation-intensive-course-with-google/overview) runs 25–29 Jan (a daily livestream plus assignments). Take it instead of the MOOC part and the build project; it is aimed at people who have built an agent and previews topic 4. Move the week 3 build project to week 13. |
| 4 | 1–7 Feb | [4. Evals](04-evals.md#teaching-notes) | Q26 cases needed to detect a 5-point gain; Q27 evaluating field extraction; Q28 estimating a new policy from logs | Replace manual ticket tagging with an LLM | **Mini mock (45 min)** in place of session 6: five random questions from topics 1–4, then one design question from the [list](#revision-and-mock-interviews). Case study: [GitHub](case-studies.md#github-copilot-testing-models-before-release), read outside session 6 |
| 5 | 8–14 Feb | [5. Design patterns](05-design-patterns.md#teaching-notes) | Q25 deciding from logs whether a cache pays; Q26 detecting query drift; Q27 cost of a 50-step agent; topic 3 Q35–Q37, held over from week 3 | An assistant for metric-definition questions | Case studies: [DoorDash](case-studies.md#doordash-guardrails-for-a-support-chatbot); skim [Manus](case-studies.md#manus-keep-the-prompt-prefix-stable) |
| 6 | 15–21 Feb | [6. AI system design](06-ai-system-design.md#teaching-notes) | Q26 load testing before launch; Q27 forecasting LLM spend; Q28 designing a text-to-SQL assistant | Classify 3 million tickets every night | Read the [Uber](case-studies.md#uber-querygpt-text-to-sql) case study, then answer Q28 out loud for 45 minutes with a diagram, in place of the session 6 practice sets |
| 7 | 22–28 Feb | [7. AI security](07-ai-security.md#teaching-notes) | Q26 measuring injection defences; Q27 securing a text-to-SQL agent; Q28 confused deputy; Q29 memory poisoning | A meeting-prep assistant | Case studies: [Meta](case-studies.md#meta-the-agents-rule-of-two) and [Stripe](case-studies.md#stripe-minions-coding-agents-without-approval-prompts) |
| 8 | 1–7 Mar | [8. Deployment](08-deployment.md#teaching-notes) | Q32 serving many fine-tuned variants; Q33 choosing GPUs | Self-host or API for a classification job | **Mini mock** covering topics 1–8. The build project needs a rented GPU for a few hours |
| 9 | 8–14 Mar | [9. Fine-tuning](09-fine-tuning.md#teaching-notes) | Q41 hosted fine-tuning options; Q42 notebook works, production doesn't; Q43 natural gradient (optional) | Weekly KPI commentary in the house style | The longest topic (43 questions): split session 5 over two days. The build project needs a rented GPU |
| 10 | 15–21 Mar | [10. Backend](10-backend.md#teaching-notes) | Q26 exporting 10 million rows as CSV; Q27 schema changes without downtime | Put the churn model behind an API | |
| 11 | 22–28 Mar | [11. Frameworks](11-frameworks.md#teaching-notes) | Q26 reliable JSON output; Q27 classifying 2,000 survey answers; Q28–Q29 durable execution engines, with [11.13.7](11-frameworks.md#11137-the-same-flow-on-dbos-and-temporal) | Pick the stack for an analytics assistant | Install `code/11_frameworks/requirements.txt` in a separate virtual environment. Case study: [Anthropic and Cognition](case-studies.md#anthropic-and-cognition-one-agent-or-several) |
| 12 | 29 Mar–4 Apr | [12. Interpretability](12-interpretability.md#teaching-notes) | Q29 a top SHAP feature is not a lever; Q30 explaining a closed-API LLM classifier | Is the screening model using a protected attribute? | **Mini mock** covering topics 5–12. The code downloads GPT-2 small (500 MB) on first run |
| 13 | 5–11 Apr | [Revision and mock interviews](#revision-and-mock-interviews) | All questions still marked "partly" or "not at all" | Three questions from the design list | Three full mock interviews; retell two [case studies](case-studies.md) aloud, 60 seconds each; the week 3 build project; one [AI trends](#talking-about-ai-trends) answer; plan the [full course](#after-the-13-weeks-one-full-course) to take next |

### If an interview is booked during the plan

Pause the plan for the days before it. Spend them on the [2-week revision plan](#2-week-revision-plan) steps for the topics you have finished, and on the Interview Q&A and Teaching notes of the topics that matter most for the role (see [Interview rounds](#interview-rounds-and-where-each-is-covered)). Then resume at the week you paused and shift the later dates. Don't skip a week to keep to the dates: topics 5, 6, 8 and 11 assume the earlier ones.

### Checks along the way

- **End of each week:** you can answer the checkpoint questions, the two new questions and the three How to check understanding questions without notes.
- **Weeks 4, 8 and 12:** in the mini mock, you answer at least four of the five random questions well. If not, spend session 6 of the next week on the topics you missed.
- **Week 13:** in the last mock interview, every design answer covers requirements, estimates, architecture, failure modes, evaluation and cost.

## 6-week plan

Two topics a week. Do the sessions from [How to study one topic](#how-to-study-one-topic) for each topic, but watch only the "Watch this first" video and one core video, and build only three projects. Take a topic's MOOC part only if the topic is new to you.

| Week | Topics | Build |
| --- | --- | --- |
| 1 | 1 LLM basics, 2 RAG | Chat with your PDFs (topic 2) |
| 2 | 3 Agents, 4 Evals | Eval suite for the PDF app (topic 4) |
| 3 | 5 Design patterns, 6 System design | Mini LLM gateway (topic 6) |
| 4 | 7 Security, 8 Deployment | Read the two build projects and write down how you would do them |
| 5 | 9 Fine-tuning, 10 Backend | Read the two build projects and write down how you would do them |
| 6 | 11 Frameworks, revision | Two [mock interviews](#revision-and-mock-interviews) |

Topic 12 (interpretability) is not in the 6-week plan. If your target role asks about explaining models, read its sections 12.3–12.5 and answer Q1–Q16 during week 6.

## 2-week revision plan

For when an interview is close. About 3–4 hours a day. Skip the MOOCs. Each topic day has the same steps:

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

Topic 12 (interpretability) is left out. If the role involves explaining models (credit, healthcare, research), replace day 13 with topic 12's sections 12.3–12.5 and questions Q1–Q16.

## Videos: core and optional

Each topic lists 6–12 videos. Watch the core ones during the topic week; save the optional ones for when you want more depth. Lengths are rounded.

| Topic | Core (about 1–2 hours) | Optional deep dives |
| --- | --- | --- |
| 1 | 3Blue1Brown chapters 5 and 6 (53 min); Karpathy, Intro to LLMs (1 h) | Karpathy, Deep Dive into LLMs (3.5 h); Let's build GPT (2 h); Stanford CS336 playlist |
| 2 | IBM, What is RAG (7 min); IBM, What is a vector database (8 min); Jerry Liu, production RAG (19 min); a few parts of RAG From Scratch | Daniel Bourke, local RAG from scratch (5.7 h); Stanford CS25 on retrieval (1.3 h) |
| 3 | ByteByteGo (5 min); Barry Zhang, effective agents (15 min); Andrew Ng, agentic workflows (13 min); IBM, What is MCP (4 min) | Anthropic's MCP workshop (1.7 h); Zhang and Murag on skills (16 min); Dex Horthy on complex codebases (21 min); Open Residency, AI agents full course (2.4 h); the Berkeley agent MOOCs (in the topic's MOOCs table) |
| 4 | Hamel Husain: concepts (14 min), error analysis (12 min), common mistakes (28 min); IBM, LLM as a judge (6 min) | Lenny's Podcast on evals (1.8 h); Stanford CS336 evaluation lecture (1.3 h) |
| 5 | Eugene Yan (17 min); IBM, prompt caching (9 min); Gaurav Sen, caching interview question (6 min) | Chip Huyen, LLMs in production (35 min); NeMo Guardrails (21 min); Langfuse tracing (11 min); $1 AI guardrails (44 min) |
| 6 | ByteByteGo, How ChatGPT works (8 min); Exponent mock interview (35 min); DataInterview, design a RAG system (11 min); continuous batching (4 min) | Inference at scale workshop (1.5 h); Stanford CS336 inference lecture (1.4 h) |
| 7 | IBM, prompt injection (11 min); Simon Willison (12 min); IBM, securing agents (10 min) | Johann Rehberger at Black Hat (39 min); Anthropic on jailbreaks (1.2 h); Microsoft AI Red Teaming 101 (1.3 h) |
| 8 | IBM, vLLM (5 min); IBM, speculative decoding (10 min); GPTQ vs GGUF vs AWQ (16 min) | Umar Jamil, quantization with PyTorch (51 min) |
| 9 | Edward Hu, LoRA (7 min); LoRA and QLoRA explained (15 min); StatQuest, RLHF (18 min); Luis Serrano, DPO (21 min); Will Brown, RL environments at scale (19 min) | Umar Jamil on LoRA and DPO (1.3 h together); Stanford CS234 DPO lecture (1.3 h); Will Brown on agentic reasoners and on RL without verifiable rewards (38 min together) |
| 10 | Hussein Nasser, HTTP request (37 min); ByteByteGo, rate limiter (8 min); SSE vs WebSockets (6 min); Arpit Bhayani, idempotency keys (17 min) | Docker crash course (1.1 h); Redis deep dive (31 min); message queues (27 min) |
| 11 | The SDK video for the framework you will use (48 min–1.9 h); Connor Shorten, DSPy (54 min) | GEPA by its author (21 min); freeCodeCamp LangGraph course (3.2 h); LangChain v1 crash course (2.5 h) |
| 12 | Anthropic, What is interpretability (4 min); 3Blue1Brown, How might LLMs store facts (23 min); Welch Labs, The Dark Matter of AI (24 min); A Data Odyssey, SHAP values (7 min); Anthropic, Tracing the thoughts of an LLM (3 min) | Josh Batson at Stanford CS25 (1.2 h); Anthropic's interpretability discussion (1 h); Neel Nanda on 80,000 Hours (3 h) |

## MOOCs: weekly parts and full courses

Every topic has a "MOOCs (full online courses)" table in its "Read and watch" section. A full course runs from about 10 hours (Agentic AI) to a semester of two-hour lectures, too much for a topic week, so each week has one part of about 2 hours (session 3). The full courses are for after the 13 weeks, or for a topic you want to go deeper in. Where a course is on Coursera or needs a paid certificate, the topic's table says so.

| Topic | Weekly part (about 2 h) | Full courses for later |
| --- | --- | --- |
| 1 | [Stanford CS224N, Spring 2024](https://www.youtube.com/playlist?list=PLoROMvodv4rOaMFbaqxPDoLWjDaRAdP9D): the transformers lecture and the pretraining lecture | CS224N in full; [MIT 6.S191](https://introtodeeplearning.com/) (or [fast.ai](https://course.fast.ai/), which starts from code) first if backpropagation and attention are new to you; [Stanford CS25](https://web.stanford.edu/class/cs25/) talks by title |
| 2 | [LLM Zoomcamp module 1](https://github.com/DataTalksClub/llm-zoomcamp/tree/main/01-agentic-rag), part 1: a RAG pipeline over an FAQ dataset, lessons 1–10 | The rest of LLM Zoomcamp (vector search, orchestration, the end-to-end project); DeepLearning.AI's RAG course on Coursera |
| 3 | [Agentic AI](https://www.deeplearning.ai/courses/agentic-ai/) (Andrew Ng), videos of module 1 (agentic workflows) and module 3 (tool use and MCP) | The three Berkeley agent MOOCs, starting with Shunyu Yao's history of agents in [Fall 2024](https://llmagents-learning.org/f24); Kaggle 5-Day AI Agents, days 2 and 3; Hugging Face MCP Course, unit 1; [Stanford CS329Z](https://cs329z.stanford.edu/) |
| 4 | [LLM Zoomcamp module 4](https://github.com/DataTalksClub/llm-zoomcamp/tree/main/04-evaluation), part 2 (RAG and agent evaluation, LLM as a judge); Agentic AI module 4 videos (evals and error analysis). If you use LangGraph or LangSmith, take LangChain Academy's free [Improving Agents with Evals](https://academy.langchain.com/courses/building-reliable-agents) in place of the Agentic AI videos | Kaggle 5-Day AI Evaluation Intensive (live 25–29 Jan 2027); Evidently's applied evaluation course; LLM Zoomcamp module 4 part 1 (Hit Rate and MRR, which link back to topic 2) |
| 5 | Agentic AI videos of module 2 (reflection) and module 5 (planning and multi-agent workflows) | [LLM Bootcamp 2023](https://fullstackdeeplearning.com/llm-bootcamp/spring-2023/): augmented language models and LLMOps; Berkeley Fall 2024 lectures by Burak Gokturk and Omar Khattab |
| 6 | [Stanford CS 329S](https://stanford-cs329s.github.io/syllabus.html) lecture notes: "Deployment" and "Diagnosis of ML system failures & data distribution shifts & monitoring" (reading, no videos) | CMU 11-868 LLM Systems slides on serving; MIT 6.5940 lecture 13; Made With ML |
| 7 | [Berkeley Understanding LLMs, Spring 2024](https://rdi.berkeley.edu/understanding_llms/s24): Nicholas Carlini's "The security of LLMs" lecture; then [Microsoft's playground labs](https://github.com/microsoft/AI-Red-Teaming-Playground-Labs) 1 and 6 (direct and indirect prompt injection, easy level) | The rest of the Spring 2024 course; Dawn Song's safety and security lecture in the Fall 2025 agents MOOC; the medium and hard labs |
| 8 | [MIT 6.5940, Fall 2024](https://hanlab.mit.edu/courses/2024-fall-65940): lecture 5 (quantization, part I) and lecture 13 (efficient LLM deployment) | MIT 6.5940 lectures 6 and 15; MLOps Zoomcamp modules 4 and 5 (deployment and monitoring); Full Stack Deep Learning 2022 lecture 5 and lab 7 |
| 9 | If you have Coursera access: the fine-tuning and RLHF material in [Generative AI with LLMs](https://www.coursera.org/learn/generative-ai-with-llms). Otherwise: [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course), unit 8 part 1 (PPO) | The [MLHP book](https://mlhp.stanford.edu/) from Stanford CS329H (RLHF and DPO); the CS224N post-training lecture; the full Deep RL course |
| 10 | [CS50 SQL](https://cs50.harvard.edu/sql/) lecture 5, "Optimizing": indexes, their time and space trade-offs, concurrency and transactions | [CMU 15-445](https://www.youtube.com/playlist?list=PLSE8ODhjZXjYMAgsGH-GtY5rJYZ6zjsd5) (the index and transaction lectures first); CS50 Web (testing, CI/CD, scalability and security); MIT Missing Semester |
| 11 | [Berkeley LLM Agents, Fall 2024](https://llmagents-learning.org/f24): the 23 Sep lecture (Chi Wang on AutoGen, Jerry Liu on LlamaIndex) or the 7 Oct lecture (Omar Khattab on DSPy), whichever matches the framework you will use | Kaggle 5-Day AI Agents (codelabs in Google ADK); the full Agentic AI course, which builds everything without a framework |
| 12 | [Kaggle Learn: Machine Learning Explainability](https://www.kaggle.com/learn/machine-learning-explainability) (permutation importance, partial dependence, SHAP), then the first notebook of [ARENA](https://learn.arena.education/) chapter 1 (TransformerLens and induction heads) | ARENA chapter 1 in full (circuits, superposition and SAEs, probing and steering); [BlueDot Impact's alignment course](https://bluedot.org/courses/alignment) |

<a id="after-the-12-weeks-one-full-course"></a>

### After the 13 weeks: one full course

Pick one full course by the kind of role you are aiming for, and take it at 4–6 hours a week alongside job applications and mock interviews:

| Target role | Course | Why |
| --- | --- | --- |
| AI engineer building applications | [Berkeley Agentic AI, Fall 2025](https://agenticai-learning.org/f25), then [LLM Zoomcamp](https://github.com/DataTalksClub/llm-zoomcamp) with its project | Current agent research and production practice, then a complete RAG and agent project for your portfolio |
| Applied scientist | [Stanford CS224N](https://web.stanford.edu/class/cs224n/), then [Stanford CS336](https://cs336.stanford.edu/) | How models are trained and post-trained, at the depth research-leaning interviews expect |
| ML platform or infrastructure | [MIT 6.5940](https://hanlab.mit.edu/courses/2024-fall-65940), then [CMU 11-868](https://llmsystem.github.io/llmsystem2026spring/) | Quantization, efficient inference and the internals of serving systems |
| Interpretability or AI safety research | [ARENA](https://learn.arena.education/) chapter 1 in full, then the Anthropic, OpenAI and Google DeepMind papers in [topic 12's reading list](12-interpretability.md#129-read-and-watch) | Hands-on circuits, SAEs and steering on open models, then the current research |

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
| 12 | Find and test a mechanism in an open model, then use it | `code/12_interpretability/gpt2_patching.py` | A laptop; a GPU helps for models above 1B |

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
| Model explanations and interpretability | SHAP and permutation importance, probes, steering, circuits, CoT faithfulness | 12, 9 | Topic 12 practice sets and ARENA exercises |
| Motivation and AI trends | Whether you follow the field and can connect news to engineering work | 3, 8, 9, 12 | [Talking about AI trends](#talking-about-ai-trends) |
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
| 8 | Q2: self-hosting vs API cost; Q6: GPU memory to serve an 8B model |
| 9 | Q10: GPU memory to fine-tune an 8B model |

**Design questions.** For each, spend 45 minutes out loud with a diagram: requirements, estimates, architecture, then failure modes, evaluation and cost.

- Topic 2, Q2: a RAG system over 10,000 internal PDFs
- Topic 3, Q23: a customer-support agent that looks up orders and issues refunds
- Topic 6, Q23: a support assistant for 2 million requests a day
- Topic 6, Q24: a nightly pipeline that extracts fields from 500,000 contracts
- Topic 6, Q28: a text-to-SQL assistant for a company's analysts
- Topic 7, Q4: defending an email assistant against prompt injection
- Topic 10, Q16: a backend that indexes 500 uploaded PDFs
- Topic 11, Q25: the stack for a document Q&A agent with approval for actions
- Topic 12, Q28: investigating whether a fine-tuned open model learned a shortcut

**Mock interview (90 minutes).** Do it with a friend, or record yourself and listen back.

1. 20 minutes: five random questions from three different topics. Pick the numbers with a random number generator, not by choice.
2. 45 minutes: one design question from the list above.
3. 25 minutes: one coding challenge.

Afterwards, write down every question where you hesitated and add it to the revision list. In one of the mock interviews, start with "What's happening in AI that interests you?" and answer it as described in the next section.

### Talking about AI trends

Many interviews include a question such as "What's happening in AI that interests you?", "What have you read recently?" or "Where do you think the field is going?". It usually comes at the start or the end, and it is short. The interviewer checks three things: that you follow the field, that you can tell what happened from what was claimed, and that you can connect news to the engineering work of the role. The follow-up question goes one level deeper ("How would a provider detect that?"), so talk only about trends you have studied.

**How to answer, in about two minutes:**

1. **Pick one or two trends, not seven.** Choose ones you have a source for and, if possible, code or a project of your own.
2. **What happened**: one or two facts, each with a date and a source ("In February 2026 Anthropic reported…").
3. **Why it matters technically**: the mechanism behind it.
4. **What it means for the work**: what you would build, measure or change because of it.
5. **What is uncertain**: who measured it, and who disagrees.

The seven trends below each link to the part of this guide that covers them. The facts were checked in December 2026. Before an interview, spend 30 minutes checking the sources for newer events.

| Trend | Facts to cite | Why it matters for an engineer | Study in this guide |
| --- | --- | --- | --- |
| Benchmarks saturate and leak | By Anthropic's account, scores on SWE-bench Verified went from about 40% to over 80% in about a year. METR (November 2026) finds the length of tasks agents can complete doubles about every 3.6 months | Public scores shortlist models; a private eval set built from your own failures decides | [Topic 4](04-evals.md#47-interview-qa), Q20 |
| Agents and MCP | Anthropic released MCP in November 2024. In December 2025 it gave MCP to the Linux Foundation's new [Agentic AI Foundation](https://www.linuxfoundation.org/press/linux-foundation-announces-the-formation-of-the-agentic-ai-foundation), co-founded with Block and OpenAI; the Linux Foundation then counted over 10,000 published MCP servers, with support in ChatGPT, Gemini, Microsoft Copilot, VS Code and Cursor. The 2026-07-28 revision made the protocol stateless (no handshake or sessions) and deprecated sampling and roots. A2A, at version 1.0.0, connects agents from different vendors to each other | Tool design, approval steps for risky actions, and the security of third-party MCP servers | [3.4 MCP on one page](03-ai-agents-memory-and-mcp.md#34-mcp-on-one-page), Q9–Q11 |
| Distillation dispute | In February 2026 Anthropic reported over 16 million exchanges with Claude through about 24,000 fraudulent accounts run for DeepSeek, Moonshot and MiniMax. A US advisory in September 2026 named six Chinese companies; China rejects the claims | Providers detect distillation from patterns (volume on narrow targets, templated prompts, coordinated accounts); check a provider's terms before training on its outputs | [Distillation in the news](09-fine-tuning.md#distillation-in-the-news-the-2026-dispute), Q26–Q27, code 9.12.7 |
| Energy and data-centre power | The IEA estimates data centres used about 485 TWh in 2025 and projects about 950 TWh in 2030. Google's median Gemini text prompt used 0.24 Wh in May 2025, 33× less than a year earlier. Reasoning responses use about 25× the energy of chat responses | Grid connections limit how fast capacity grows; energy per request falls with the same levers as cost (batching, smaller models, shorter outputs, caching, routing) | [Electricity and power](08-deployment.md#electricity-and-power), Q27–Q28, code 8.12.9 |
| AI that helps build AI | Anthropic reported that over 80% of code merged into its codebase in May 2026 was written by Claude. OpenAI says it has an automated research intern and aims for an automated AI researcher by March 2028. METR finds models show worse judgment than experts where feedback is slow or unclear | Self-improvement loops work where an automatic checker scores the result; judges can be gamed, and the evaluator becomes the weak point | [9.8 AI that helps build AI](09-fine-tuning.md#98-ai-that-helps-build-ai), Q28–Q33, code 9.12.8–9.12.11 |
| Bots on the web | AI companies use separate crawler names for training, search and user-requested fetches, so sites can allow one and block another. CDNs have enforced these rules since 2025, and Anthropic has honoured a robots.txt "no AI training" signal (the `__usage_ai-training` token, an IETF draft) since 30 October 2026 | A crawler or agent you build must read robots.txt and usage signals, identify itself and stay within rate limits; sites verify bots by IP range or signature | [3.6 Agents and crawlers on the web](03-ai-agents-memory-and-mcp.md#36-agents-and-crawlers-on-the-web), Q24–Q28, code 3.9.5–3.9.7 |
| Interpretability | Anthropic's December 2026 update says white-box monitoring runs on its training runs and internal deployments but is "not yet reliable enough to serve as a primary line of defense", and that Claude Mythos 5.2 is better than earlier models at solving problems without writing its reasoning down | Written reasoning is not always a faithful explanation; internal methods need open weights; probes on activations can be cheap monitors | [12.8 Interpretability in practice](12-interpretability.md#128-interpretability-in-practice-20232026), Q25, Q27 |

**An example answer** (about 90 seconds):

> "I've been following how labs use AI to build AI. Anthropic reported that over 80% of the code merged into its codebase in May 2026 was written by Claude, and OpenAI says it now has an automated research intern. What interests me is where these loops work. They work when an automatic checker scores the result, like tests passing or a kernel running faster. They fail when a model judge does the scoring, because training learns the judge's mistakes. I tried this on a small scale. A model trained on its own solutions that a checker accepted went from 4% to 42% correct, but with a lenient judge it reached 21% while the judge approved 71%. So in my own work I put the effort into the evaluator first. The part I'm unsure about is how far this goes: the figures come from the labs themselves, and METR finds models still show worse judgment than experts where feedback is slow."

The small-scale result in the middle is code [9.12.8](09-fine-tuning.md#9128-a-model-that-improves-on-its-own-checked-solutions). Use it only after you have run it yourself, and replace it with your own project's numbers where you have them.

**Mistakes to avoid:**

- A number without a date or a source. Say "in May 2026, by Anthropic's own count", not "80% of code is written by AI".
- Repeating a lab's claim as settled fact. Say who measured it, and mention independent measurements such as METR's where they exist.
- Picking a trend you cannot go one level deeper on. If you mention distillation, be ready for "how would you detect it?"
- Giving one side of a dispute. On distillation, say that China rejects the claims and that some industry leaders doubt how much distillation adds.
- Hype words such as "AGI next year" or "game-changing". State what happened and what it changes for the work.

## Setup and costs

Set up once, before week 1:

```bash
git clone https://github.com/gkumar2702/ai-engineering-study-guide.git && cd ai-engineering-study-guide
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...   # only for the samples and projects that call a model
```

Topic 11 pins framework versions in its own `code/11_frameworks/requirements.txt`; install those in a separate virtual environment.

| Needs | Topics |
| --- | --- |
| Nothing beyond `requirements.txt` | Most code samples in every topic. They use NumPy, small local models or scripted stand-ins for the LLM, so they run on a laptop without an API key. |
| An API key | 1.6.5, 2.7.6, 5.10.5, 6.10.5, 6.10.6, 7.12.4, and the real-model options in topics 3 and 4. Each makes a few short calls. |
| A Linux machine with a GPU | 8.12.8 (vLLM) and 9.12.6 (PEFT and TRL), and build projects 8 and 9. Renting one GPU for a few hours is enough. |
| Postgres, Redis or Docker | 2.7.7 (pgvector), the Dockerfile in topic 10, and build projects 2, 6, 10 and 11 |
| A 500 MB model download | 12.11.4–12.11.7, which use GPT-2 small; `transformers` downloads it on first run |

Each topic's Code section states which samples were run and which need a key or a GPU. On 26 Dec 2026, 177 of the 188 tests passed in one Python environment that lacked the `mcp` package (topics 1 to 10 and 12); 4 more need GPT-2 small, which was not cached that day, and last passed on 20 Dec. The MCP server test, `code/03_agents/test_mcp_client.py`, passed with `mcp` 2.4.0 from `requirements.txt` in a separate virtual environment. Topic 11's 6 tests need the framework versions in `code/11_frameworks/requirements.txt`, also in a separate virtual environment; on 20 Dec 2026 the first 4 passed there and with the latest releases, and on 23 Dec 2026 they passed again after the guide's text changed; on 21 Dec 2026 all 6 passed, including the DBOS and Temporal crash tests (the Temporal test downloads the Temporal dev server on its first run).

## Progress checklist

Copy this list into your notes and tick items as you finish them.

| Topic | Concepts read | MOOC part | Code run | Teaching notes exercises | Q&A answered | Practice set | Build project |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. LLM basics | ☐ | ☐ | ☐ | ☐ 3 | ☐ 24 | ☐ | ☐ |
| 2. RAG | ☐ | ☐ | ☐ | ☐ 3 | ☐ 24 | ☐ | ☐ |
| 3. Agents and MCP | ☐ | ☐ | ☐ | ☐ 3 | ☐ 38 | ☐ | ☐ |
| 4. Evals | ☐ | ☐ | ☐ | ☐ 3 | ☐ 28 | ☐ | ☐ |
| 5. Design patterns | ☐ | ☐ | ☐ | ☐ 3 | ☐ 27 | ☐ | ☐ |
| 6. System design | ☐ | ☐ | ☐ | ☐ 3 | ☐ 28 | ☐ | ☐ |
| 7. Security | ☐ | ☐ | ☐ | ☐ 3 | ☐ 29 | ☐ | ☐ |
| 8. Deployment | ☐ | ☐ | ☐ | ☐ 3 | ☐ 33 | ☐ | ☐ |
| 9. Fine-tuning | ☐ | ☐ | ☐ | ☐ 3 | ☐ 43 | ☐ | ☐ |
| 10. Backend | ☐ | ☐ | ☐ | ☐ 3 | ☐ 27 | ☐ | ☐ |
| 11. Frameworks | ☐ | ☐ | ☐ | ☐ 3 | ☐ 29 | ☐ | ☐ |
| 12. Interpretability | ☐ | ☐ | ☐ | ☐ 3 | ☐ 30 | ☐ | ☐ |
