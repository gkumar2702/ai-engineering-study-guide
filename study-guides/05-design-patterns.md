# Study guide, week 5: Seven AI engineering design patterns

**8–14 February 2027** · [Topic file](../05-design-patterns.md) · [All study guides](README.md) · [Dated plan](../STUDY_GUIDE.md#dated-plan-11-january-to-11-april-2027)

By Sunday you should be able to:

- match a problem to one of the seven patterns
- explain prompt caching and what breaks it
- say when a semantic cache is worth the risk
- place guardrails without making every reply slow

Also answer topic 3 [Q35–Q37](../03-ai-agents-memory-and-mcp.md#context-memory-and-completion) this week, held over from week 3, and run [3.9.10](../03-ai-agents-memory-and-mcp.md#3910-rules-that-survive-compaction-and-memories-that-expire).

## The week in 7–10 AM mornings

| Day | Session | Time |
| --- | --- | --- |
| Mon | [1. Concepts](#1-concepts) | 2 h |
| Tue | [2. Depth and videos](#2-depth-and-videos) | up to 3 h |
| Wed | [3. MOOC part](#3-mooc-part) | 2 h |
| Thu | [4. Code and exercises](#4-code-and-exercises) | 2.5 h |
| Fri | [5. Questions](#5-questions), [6. Revision and case studies](#6-revision-and-case-studies) | 2.5 h |
| Sat | [7. Build project](#7-build-project) | 3 h |
| Sun | [8. Close the week](#8-close-the-week), then catch up | 0.5 h |

The time left in each morning is for catching up and for questions you marked ✗.

## 1. Concepts

- [ ] Watch first: [Eugene Yan: Building blocks for LLM systems](https://www.youtube.com/watch?v=LzeC1AQ-U5o) (17 min)
- [ ] Cover the "What is true" column of [Common misconceptions](../05-design-patterns.md#common-misconceptions) and answer each one
- [ ] Read [5.1 The seven patterns at a glance](../05-design-patterns.md#51-the-seven-patterns-at-a-glance)
- [ ] Read [5.3 Key concepts](../05-design-patterns.md#53-key-concepts). Write down each term you can't explain in one sentence
- [ ] Watch the lesson video: [LLM Design Patterns Explained: Caching, Guardrails, User Feedback and Observability](https://youtu.be/GR6AqHK4zaw) (28 min)

## 2. Depth and videos

- [ ] Read [the hardest idea](../05-design-patterns.md#the-hardest-idea-explained): "A semantic cache trades a small saving for a risk of wrong answers, and the trade is usually worse than it looks"
- [ ] Read [5.2 Which pattern for which problem](../05-design-patterns.md#52-which-pattern-for-which-problem)
- [ ] Read [5.4 Caching](../05-design-patterns.md#54-caching)
- [ ] Read [5.5 Guardrails and defensive UX](../05-design-patterns.md#55-guardrails-and-defensive-ux)
- [ ] Read [5.6 User feedback](../05-design-patterns.md#56-user-feedback)
- [ ] Read [5.7 LLM observability](../05-design-patterns.md#57-llm-observability)
- [ ] Videos: IBM, prompt caching (9 min); Gaurav Sen, caching interview question (6 min). Links are in [Read and watch](../05-design-patterns.md#58-read-and-watch)

## 3. MOOC part

- [ ] [Agentic AI modules 2 and 5](../05-design-patterns.md#moocs-full-online-courses) (about 2 h). Lecture details are in the [MOOC plan](../STUDY_GUIDE.md#moocs-weekly-parts-and-full-courses)

## 4. Code and exercises

Run each script, compare your output with the page, change one parameter and predict the result first.

- [ ] [5.10.1 A semantic cache with an entity guard](../05-design-patterns.md#5101-a-semantic-cache-with-an-entity-guard)
- [ ] [5.10.2 Input and output guardrails with retry and fallback](../05-design-patterns.md#5102-input-and-output-guardrails-with-retry-and-fallback)
- [ ] [5.10.3 Tracing a RAG request with OpenTelemetry](../05-design-patterns.md#5103-tracing-a-rag-request-with-opentelemetry)
- [ ] [5.10.4 The feedback loop](../05-design-patterns.md#5104-the-feedback-loop)
- [ ] [5.10.5 Prompt caching with the Claude API](../05-design-patterns.md#5105-prompt-caching-with-the-claude-api)
- [ ] [5.10.6 What the cache hit rate does to an agent's cost](../05-design-patterns.md#5106-what-the-cache-hit-rate-does-to-an-agents-cost)
- [ ] [Exercise 1](../05-design-patterns.md#exercises): By hand: what prompt caching saves, and how a timestamp breaks it
- [ ] [Exercise 2](../05-design-patterns.md#exercises): Change a script: how the slow tail moves p95

## 5. Questions

Answer aloud before you open each one, and mark it ✓, partly or ✗. **★** marks a checkpoint question; do these first, then the ones marked **new**. If you run out of time, leave the rest for revision.

**[Choosing patterns](../05-design-patterns.md#choosing-patterns)**

- [ ] Q1. Walk me through the main design patterns for LLM systems. ★
- [ ] Q2. Prompting, RAG or fine-tuning: how do you choose?
- [ ] Q3. You're launching a new LLM feature next month. Which patterns do you add first?

**[Caching](../05-design-patterns.md#caching)**

- [ ] Q4. What kinds of caching can an LLM application use?
- [ ] Q5. Design a semantic cache. What can go wrong? ★
- [ ] Q6. How does prompt caching work, and how do you structure prompts for it?
- [ ] Q7. How do you handle cache invalidation, personalization and privacy?
- [ ] Q8. How do you measure whether caching works?

**[Guardrails and defensive UX](../05-design-patterns.md#guardrails-and-defensive-ux)**

- [ ] Q9. What guardrails would you put around an LLM application, and where? ★
- [ ] Q10. Would you build guardrails yourself or use a library such as NeMo Guardrails, Guardrails AI or Llama Guard?
- [ ] Q11. Guardrails add latency. How do you keep it low?
- [ ] Q12. What is defensive UX? Give examples.
- [ ] Q13. How do you reduce hallucinations at the system level?
- [ ] Q14. How do you measure whether a guardrail is good?

**[User feedback](../05-design-patterns.md#user-feedback)**

- [ ] Q15. How would you collect user feedback for an LLM feature?
- [ ] Q16. How do you turn feedback into improvements, and what are the pitfalls?
- [ ] Q17. You ship prompt v7. Its thumbs-down rate is higher than v6's. Is v7 worse?

**[Observability](../05-design-patterns.md#observability)**

- [ ] Q18. What is LLM observability, and how is it different from evals?
- [ ] Q19. What would you record for each LLM request?
- [ ] Q20. Which metrics and alerts would you set up?
- [ ] Q21. A user says the bot gave a wrong refund policy yesterday. How do you debug it? ★
- [ ] Q22. How do you handle privacy in LLM logs and traces?

**[Agentic evals and fine-tuning](../05-design-patterns.md#agentic-evals-and-fine-tuning)**

- [ ] Q23. Why do agents need their own eval pattern?
- [ ] Q24. Where does fine-tuning fit among the patterns?

**[Cost analysis and drift](../05-design-patterns.md#cost-analysis-and-drift)**

- [ ] Q25. How do you decide from logs whether a response cache is worth building? **new**
- [ ] Q26. How do you detect that user queries are drifting away from what your eval set covers? **new**
- [ ] Q27. Your agent takes 50 steps per task. How do you keep its cost down? **new**

## 6. Revision and case studies

- [ ] Answer again last week's questions marked partly or ✗ (30 min)
- [ ] Read the case study [DoorDash: guardrails for a support chatbot](../case-studies.md#doordash-guardrails-for-a-support-chatbot)
- [ ] Read the case study [Manus: keep the prompt prefix stable (skim)](../case-studies.md#manus-keep-the-prompt-prefix-stable)
- [ ] Say one 60-second answer aloud without reading

## 7. Build project

- [ ] [Add caching, guardrails, tracing and feedback to the week 2 app](../05-design-patterns.md#511-build-project). Build the smallest version that works and measure one thing

## 8. Close the week

- [ ] [Exercise 3](../05-design-patterns.md#exercises), aloud in 15 minutes: Design: an assistant that answers metric-definition questions
- [ ] The [check questions](../05-design-patterns.md#how-to-check-understanding), aloud
- [ ] Add anything you couldn't answer to your revision list

## If you only have three hours

Watch the first video, read [5.3 Key concepts](../05-design-patterns.md#53-key-concepts) and [the hardest idea](../05-design-patterns.md#the-hardest-idea-explained), then answer Q1, Q5, Q9, Q21 and the check questions.

---

[← Week 4](04-evals.md) · [All study guides](README.md) · [Week 6 →](06-ai-system-design.md)
