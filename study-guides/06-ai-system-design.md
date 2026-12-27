# Study guide, week 6: AI system design

**15–21 February 2027** · [Topic file](../06-ai-system-design.md) · [All study guides](README.md) · [Dated plan](../STUDY_GUIDE.md#dated-plan-11-january-to-11-april-2027)

By Sunday you should be able to:

- run a 45-minute design answer in a fixed order
- estimate tokens, cost and peak load without notes
- explain retries, backoff, jitter and circuit breakers
- design a text-to-SQL assistant for analysts

Optional reading: [Airbnb: a test migration with LLMs](../case-studies.md#airbnb-a-test-migration-with-llms), an example for the batch questions.

## The week in 7–10 AM mornings

| Day | Session | Time |
| --- | --- | --- |
| Mon | [1. Concepts](#1-concepts) | 2 h |
| Tue | [2. Depth and videos](#2-depth-and-videos) | up to 3 h |
| Wed | [3. MOOC part](#3-mooc-part) | 2 h |
| Thu | [4. Code and exercises](#4-code-and-exercises) | 2.5 h |
| Fri | [5. Questions](#5-questions), [6. Revision and design answer](#6-revision-and-design-answer) | 2.5 h |
| Sat | [7. Build project](#7-build-project) | 3 h |
| Sun | [8. Close the week](#8-close-the-week), then catch up | 0.5 h |

The time left in each morning is for catching up and for questions you marked ✗.

## 1. Concepts

- [ ] Watch first: [ByteByteGo: How ChatGPT works](https://www.youtube.com/watch?v=bSvTVREwSNw) (8 min)
- [ ] Cover the "What is true" column of [Common misconceptions](../06-ai-system-design.md#common-misconceptions) and answer each one
- [ ] Read [6.1 How to run a design interview](../06-ai-system-design.md#61-how-to-run-a-design-interview)
- [ ] Read [6.3 Key concepts](../06-ai-system-design.md#63-key-concepts). Write down each term you can't explain in one sentence
- [ ] Watch the lesson video: [AI System Design Explained: Cost, Rate Limits, Model Routing, Retries and Outages](https://youtu.be/eyj_TWrQY6E) (29 min)

## 2. Depth and videos

- [ ] Read [the hardest idea](../06-ai-system-design.md#the-hardest-idea-explained): "Retry storms: how retries turn a short failure into a long one"
- [ ] Read [6.2 Reference architecture](../06-ai-system-design.md#62-reference-architecture)
- [ ] Read [6.4 Back-of-envelope formulas](../06-ai-system-design.md#64-back-of-envelope-formulas)
- [ ] Read [6.5 Reliability: errors, retries, fallbacks](../06-ai-system-design.md#65-reliability-errors-retries-fallbacks)
- [ ] Read [6.6 Latency and cost levers](../06-ai-system-design.md#66-latency-and-cost-levers)
- [ ] Read [6.7 Three worked designs](../06-ai-system-design.md#67-three-worked-designs)
- [ ] Videos: Exponent mock interview (35 min); DataInterview, design a RAG system (11 min); continuous batching (4 min). Links are in [Read and watch](../06-ai-system-design.md#68-read-and-watch)

## 3. MOOC part

- [ ] [CS 329S notes: deployment, and failures and monitoring](../06-ai-system-design.md#moocs-full-online-courses) (about 2 h). Lecture details are in the [MOOC plan](../STUDY_GUIDE.md#moocs-weekly-parts-and-full-courses)

## 4. Code and exercises

Run each script, compare your output with the page, change one parameter and predict the result first.

- [ ] [6.10.1 Capacity and cost estimates](../06-ai-system-design.md#6101-capacity-and-cost-estimates)
- [ ] [6.10.2 A mini LLM gateway](../06-ai-system-design.md#6102-a-mini-llm-gateway)
- [ ] [6.10.3 Tests for the gateway](../06-ai-system-design.md#6103-tests-for-the-gateway)
- [ ] [6.10.4 Evaluating routing policies](../06-ai-system-design.md#6104-evaluating-routing-policies)
- [ ] [6.10.5 Measuring time to first token with streaming](../06-ai-system-design.md#6105-measuring-time-to-first-token-with-streaming)
- [ ] [6.10.6 Submitting work to the Batch API](../06-ai-system-design.md#6106-submitting-work-to-the-batch-api)
- [ ] Run `pytest -q` in `code/06_system_design`
- [ ] [Exercise 1](../06-ai-system-design.md#exercises): By hand: size an internal analytics assistant
- [ ] [Exercise 2](../06-ai-system-design.md#exercises): Change a script: tune the circuit breaker's cooldown

## 5. Questions

Answer aloud before you open each one, and mark it ✓, partly or ✗. **★** marks a checkpoint question; do these first, then the ones marked **new**. If you run out of time, leave the rest for revision.

**[Process and sizing](../06-ai-system-design.md#process-and-sizing)**

- [ ] Q1. How do you approach an AI system design interview? ★
- [ ] Q2. Estimate the daily cost of an assistant that handles 2 million requests a day. ★
- [ ] Q3. Will that traffic fit within the provider's rate limits? What if it doesn't?
- [ ] Q4. Explain throughput vs latency for LLM serving.

**[Routing, gateways and tenancy](../06-ai-system-design.md#routing-gateways-and-tenancy)**

- [ ] Q5. How would you route requests between models?
- [ ] Q6. How do you evaluate a router?
- [ ] Q7. What is an LLM gateway, and why use one?
- [ ] Q8. Where do caches go in an LLM system?
- [ ] Q9. How do you design for multiple tenants?

**[Reliability](../06-ai-system-design.md#reliability)**

- [ ] Q10. The primary model provider has an outage. What happens in your system? ★
- [ ] Q11. How should retries work for LLM calls?
- [ ] Q12. What does a circuit breaker add on top of retries?
- [ ] Q13. Why do tools and requests need to be idempotent?
- [ ] Q14. How do you handle timeouts and errors in streamed responses?

**[Latency and streaming](../06-ai-system-design.md#latency-and-streaming)**

- [ ] Q15. Which latency metrics matter, and to whom?
- [ ] Q16. How do you design streaming from the model to the browser?
- [ ] Q17. The assistant feels slow. How do you make it faster?

**[Batch, queues and long-running work](../06-ai-system-design.md#batch-queues-and-long-running-work)**

- [ ] Q18. When do you use batch processing instead of real-time calls?
- [ ] Q19. Design an asynchronous LLM pipeline with queues.
- [ ] Q20. How do you run agents that take minutes or hours?

**[Context and budgets](../06-ai-system-design.md#context-and-budgets)**

- [ ] Q21. How do you manage token budgets and context?
- [ ] Q22. In a system design, how do you decide between RAG and fine-tuning?

**[Full designs](../06-ai-system-design.md#full-designs)**

- [ ] Q23. Design a customer-support assistant for 2 million requests a day. ★
- [ ] Q24. Design a pipeline that extracts fields from 500,000 contracts every night.
- [ ] Q25. Your LLM costs are three times the budget. What do you do?

**[Load testing and forecasting](../06-ai-system-design.md#load-testing-and-forecasting)**

- [ ] Q26. How do you load-test an LLM application before launch? **new**
- [ ] Q27. How do you forecast next quarter's LLM spend? **new**

**[Analytics designs](../06-ai-system-design.md#analytics-designs)**

- [ ] Q28. Design a text-to-SQL assistant for a company's analysts. **new**

## 6. Revision and design answer

- [ ] Answer again last week's questions marked partly or ✗ (30 min)
- [ ] Read the case study [Uber QueryGPT: text-to-SQL](../case-studies.md#uber-querygpt-text-to-sql)
- [ ] Answer [Q28](../06-ai-system-design.md#analytics-designs) aloud for 45 minutes, with a diagram

## 7. Build project

- [ ] [A mini LLM gateway as an HTTP service](../06-ai-system-design.md#611-build-project). Build the smallest version that works and measure one thing

## 8. Close the week

- [ ] [Exercise 3](../06-ai-system-design.md#exercises), aloud in 15 minutes: Design: classify 3 million support tickets every night for a dashboard
- [ ] The [check questions](../06-ai-system-design.md#how-to-check-understanding), aloud
- [ ] Add anything you couldn't answer to your revision list

## If you only have three hours

Watch the first video, read [6.3 Key concepts](../06-ai-system-design.md#63-key-concepts) and [the hardest idea](../06-ai-system-design.md#the-hardest-idea-explained), then answer Q1, Q2, Q10, Q23 and the check questions.

---

[← Week 5](05-design-patterns.md) · [All study guides](README.md) · [Week 7 →](07-ai-security.md)
