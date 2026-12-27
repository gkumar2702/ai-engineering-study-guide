# Study guide, week 10: Backend

**15–21 March 2027** · [Topic file](../10-backend.md) · [All study guides](README.md) · [Dated plan](../STUDY_GUIDE.md#dated-plan-11-january-to-11-april-2027)

By Sunday you should be able to:

- follow a request through an AI service and name each part
- make a retried request or job safe to run twice
- read a query plan and choose an index
- explain rate limiting, queues and streaming

Q3 was corrected on 23 December: a 500 means the outcome is unknown, so look the operation up. For SQL practice, use [PostgreSQL Exercises](https://pgexercises.com/).

## The week in 7–10 AM mornings

| Day | Session | Time |
| --- | --- | --- |
| Mon | [1. Concepts](#1-concepts) | 2 h |
| Tue | [2. Depth and videos](#2-depth-and-videos) | up to 3 h |
| Wed | [3. MOOC part](#3-mooc-part) | 2 h |
| Thu | [4. Code and exercises](#4-code-and-exercises) | 2.5 h |
| Fri | [5. Questions](#5-questions), [6. Revision and practice](#6-revision-and-practice) | 2.5 h |
| Sat | [7. Build project](#7-build-project) | 3 h |
| Sun | [8. Close the week](#8-close-the-week), then catch up | 0.5 h |

The time left in each morning is for catching up and for questions you marked ✗.

## 1. Concepts

- [ ] Watch first: [Hussein Nasser: The journey of an HTTP request](https://www.youtube.com/watch?v=K2qV6VpfR7I) (37 min)
- [ ] Cover the "What is true" column of [Common misconceptions](../10-backend.md#common-misconceptions) and answer each one
- [ ] Read [10.1 The request path of an AI service](../10-backend.md#101-the-request-path-of-an-ai-service)
- [ ] Read [10.2 Key concepts](../10-backend.md#102-key-concepts). Write down each term you can't explain in one sentence
- [ ] Watch the lesson video: [Backend for AI Engineers: APIs, Postgres, Caching, Queues, and Streaming](https://youtu.be/3jfcZvQYEvE) (34 min)

## 2. Depth and videos

- [ ] Read [the hardest idea](../10-backend.md#the-hardest-idea-explained): "Why a retried request or a redelivered job must be safe to run twice"
- [ ] Read [10.3 API design](../10-backend.md#103-api-design)
- [ ] Read [10.4 Authentication and authorization](../10-backend.md#104-authentication-and-authorization)
- [ ] Read [10.5 Postgres, SQL and indexes](../10-backend.md#105-postgres-sql-and-indexes)
- [ ] Read [10.6 Caching with Redis](../10-backend.md#106-caching-with-redis)
- [ ] Read [10.7 Queues, background jobs and webhooks](../10-backend.md#107-queues-background-jobs-and-webhooks)
- [ ] Read [10.8 Rate limits, timeouts, retries and load balancing](../10-backend.md#108-rate-limits-timeouts-retries-and-load-balancing)
- [ ] Read [10.9 Streaming: SSE and WebSockets](../10-backend.md#109-streaming-sse-and-websockets)
- [ ] Read [10.10 Docker, CI/CD, logs and metrics](../10-backend.md#1010-docker-cicd-logs-and-metrics)
- [ ] Videos: ByteByteGo, rate limiter (8 min); SSE vs WebSockets (6 min); Arpit Bhayani, idempotency keys (17 min). Links are in [Read and watch](../10-backend.md#1011-read-and-watch)

## 3. MOOC part

- [ ] [CS50 SQL lecture 5, Optimizing](../10-backend.md#moocs-full-online-courses) (about 2 h). Lecture details are in the [MOOC plan](../STUDY_GUIDE.md#moocs-weekly-parts-and-full-courses)

## 4. Code and exercises

Run each script, compare your output with the page, change one parameter and predict the result first.

- [ ] [10.13.1 Notes API](../10-backend.md#10131-notes-api)
- [ ] [10.13.2 API tests](../10-backend.md#10132-api-tests)
- [ ] [10.13.3 Indexes, pagination and transactions](../10-backend.md#10133-indexes-pagination-and-transactions)
- [ ] [10.13.4 Job queue and webhooks](../10-backend.md#10134-job-queue-and-webhooks)
- [ ] [10.13.5 Load-balancing policies](../10-backend.md#10135-load-balancing-policies)
- [ ] [10.13.6 Dockerfile and CI workflow](../10-backend.md#10136-dockerfile-and-ci-workflow)
- [ ] Run `pytest -q` in `code/10_backend`
- [ ] [Exercise 1](../10-backend.md#exercises): By hand: a token bucket
- [ ] [Exercise 2](../10-backend.md#exercises): Change a script: more worker crashes

## 5. Questions

Answer aloud before you open each one, and mark it ✓, partly or ✗. **★** marks a checkpoint question; do these first, then the ones marked **new**. If you run out of time, leave the rest for revision.

**[API design](../10-backend.md#api-design)**

- [ ] Q1. Design the API for a chat feature backed by an LLM.
- [ ] Q2. What does idempotent mean, and which HTTP methods are idempotent?
- [ ] Q3. How do you make a POST that charges money safe to retry? ★
- [ ] Q4. OFFSET pagination or cursor pagination?
- [ ] Q5. Two users edit the same document at the same time. How do you avoid losing an update?

**[Auth](../10-backend.md#auth)**

- [ ] Q6. What is the difference between authentication and authorization, and between 401 and 403?
- [ ] Q7. How does a JWT work, and what are its risks?
- [ ] Q8. Explain the OAuth 2.0 authorization code flow with PKCE.
- [ ] Q9. How should passwords be stored?
- [ ] Q10. How do you authenticate an LLM agent that calls your API on a user's behalf?

**[Data](../10-backend.md#data)**

- [ ] Q11. How does a B-tree index work, and how do you choose composite index column order?
- [ ] Q12. What are transaction isolation levels, and what is a lost update? ★
- [ ] Q13. What is the N+1 query problem and how do you find it?
- [ ] Q14. How do you cache responses, and how do you keep the cache correct?
- [ ] Q15. Postgres or a NoSQL store for an AI application?

**[Async work](../10-backend.md#async-work)**

- [ ] Q16. A user uploads 500 PDFs to index. How does the backend handle it? ★
- [ ] Q17. What delivery guarantees do message queues give, and how do you handle duplicates?
- [ ] Q18. How do you send and receive webhooks securely and reliably?
- [ ] Q19. What is the outbox pattern and when do you need it?

**[Reliability and operations](../10-backend.md#reliability-and-operations)**

- [ ] Q20. Design a rate limiter for an LLM API. ★
- [ ] Q21. How do you set timeouts and retries for calls to a model provider?
- [ ] Q22. Which load-balancing policy would you use for LLM inference servers, and why?
- [ ] Q23. When do you use SSE and when WebSockets?
- [ ] Q24. What goes into a CI/CD pipeline for an AI service?
- [ ] Q25. What do you log, measure and alert on for an LLM-backed API?

**[Data-heavy endpoints and schema changes](../10-backend.md#data-heavy-endpoints-and-schema-changes)**

- [ ] Q26. Design an endpoint that exports a query result of 10 million rows as a CSV. **new**
- [ ] Q27. How do you change a database schema without downtime? **new**

## 6. Revision and practice

- [ ] Answer again last week's questions marked partly or ✗ (30 min)
- [ ] 8–10 questions from the [practice sets](../10-backend.md#practice-questions-online) (30 min)

## 7. Build project

- [ ] [Notes and Q&A API with login, cache, job queue and streaming](../10-backend.md#1014-build-project). Build the smallest version that works and measure one thing

## 8. Close the week

- [ ] [Exercise 3](../10-backend.md#exercises), aloud in 15 minutes: Design: put the churn model behind an API
- [ ] The [check questions](../10-backend.md#how-to-check-understanding), aloud
- [ ] Add anything you couldn't answer to your revision list

## If you only have three hours

Watch the first video, read [10.2 Key concepts](../10-backend.md#102-key-concepts) and [the hardest idea](../10-backend.md#the-hardest-idea-explained), then answer Q3, Q12, Q16, Q20 and the check questions.

---

[← Week 9](09-fine-tuning.md) · [All study guides](README.md) · [Week 11 →](11-frameworks.md)
