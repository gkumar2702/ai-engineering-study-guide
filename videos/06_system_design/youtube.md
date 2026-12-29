# YouTube text

**Title:** AI System Design Explained: Cost, Rate Limits, Model Routing, Retries and Outages

**Description:**

Design a support assistant for an online shop with two million questions a day. This lesson goes through the whole design, step by step: which questions to ask first, how to calculate cost and load on paper, how to draw the system, how to choose between a small and a large model, and what happens when the model provider fails. You'll see how retries can turn ten bad seconds into an outage that doesn't end, why a simple routing rule can look better than it is, and how to present a complete design in a 45-minute interview.

It helps to know the earlier lessons on language models, retrieval (RAG), agents, evals and design patterns.

Lesson 6 of 12. All lessons in order: https://www.youtube.com/playlist?list=PLIggSWRWr4Yc
Study guide with notes, code and tests: https://github.com/gkumar2702/ai-engineering-study-guide

Chapters:
0:00 What system design is
1:29 Ask before you design
2:54 What does it cost?
5:26 Does it fit?
8:29 The parts of the system
10:44 Which model for which question?
13:23 How long do people wait?
15:36 When the provider fails
20:16 Many customers, one system
22:24 Work that can wait
25:03 The complete answer
27:28 Common mistakes and recap

The traffic, the number of tokens, the speed and the cost of a mistake are assumptions for the example. Cost and load are calculated from them. The outage, waiting-line, circuit-breaker, slow-request and shared-system results are simulations made for this lesson. The routing test uses 32 older questions and 40 new ones. All of them were written and labelled by hand, and the lengths of the new ones were chosen so that they give no hint. It is a small example, not a benchmark. Prices and limits are from 26 December 2026 and can change.

Sources:
Prices, Claude documentation: https://platform.claude.com/docs/en/about-claude/pricing
Rate limits and spend limits, Claude documentation: https://platform.claude.com/docs/en/api/rate-limits
Errors, Claude documentation: https://platform.claude.com/docs/en/api/errors
Batch processing, Claude documentation: https://platform.claude.com/docs/en/build-with-claude/batch-processing
RouteLLM (Ong et al.): https://arxiv.org/abs/2406.18665
Handling overload, Google SRE book: https://sre.google/sre-book/handling-overload/
Addressing cascading failures, Google SRE book: https://sre.google/sre-book/addressing-cascading-failures/
Exponential backoff and jitter, AWS: https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/
Circuit breaker, Martin Fowler: https://martinfowler.com/bliki/CircuitBreaker.html
Idempotency, Stripe: https://stripe.com/blog/idempotency
Building a generative AI platform, Chip Huyen: https://huyenchip.com/2024/07/25/genai-platform.html
Embedding model: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

Voice: Kokoro (Apache 2.0). The narration is a synthetic voice.

**Tags:** AI system design, LLM system design, system design interview, rate limits, LLM cost, model routing, circuit breaker, retries, LLM gateway, multi-tenancy, batch processing, AI engineering
