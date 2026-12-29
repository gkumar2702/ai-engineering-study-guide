# YouTube text

**Title:** LLM Design Patterns Explained: Caching, Guardrails, User Feedback and Observability

**Description:**

An AI assistant works in the demo. Then real customers arrive, the bill grows, and nobody can explain a wrong answer. This lesson covers the parts around the language model that solve these problems: prompt caching, exact and semantic response caches, guardrails, defensive UX, user feedback, and tracing. You'll see how to calculate whether a cache is worth it, how to test a guardrail for missed attacks and for blocked customers, why a few clicks can point to the wrong version, and how to find the reason for one bad answer.

It helps to know the earlier lessons on language models, retrieval (RAG), agents and evals.

Lesson 5 of 12. All lessons in order: https://www.youtube.com/playlist?list=PLIggSWRWr4Yc
Study guide with notes, code and tests: https://github.com/gkumar2702/ai-engineering-study-guide

Chapters:
0:00 What the patterns are
1:51 Which pattern first
3:34 Prompt caching
7:30 Response caches
11:03 Is a response cache worth it?
12:43 Guardrails
17:03 Designing for wrong answers
18:26 User feedback
20:57 Seeing what happened
24:02 Putting it together
26:33 Common mistakes and recap

The measurements are small tests made for this video, not benchmarks. Prompt caching was timed with SmolLM2-360M on a laptop processor. The semantic cache test uses all-MiniLM-L6-v2 on 64 question pairs that were written to be difficult and labelled by hand. The prompt-injection test uses 80 messages written for this video, with a short list of word patterns and with Qwen2.5-1.5B-Instruct. Larger or specially trained models should do better. The feedback, trace and waiting-time examples are simulations. Slides marked "example", "simulation" or "calculated" are not measurements. Prices are from 26 December 2026 and can change.

Sources:
Patterns for building LLM-based systems and products, Eugene Yan: https://eugeneyan.com/writing/llm-patterns/
Prompt caching, Claude documentation: https://platform.claude.com/docs/en/build-with-claude/prompt-caching
Prices, Claude documentation: https://platform.claude.com/docs/en/about-claude/pricing
Context engineering for AI agents, Manus: https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus
Support automation with guardrails, DoorDash: https://careersatdoordash.com/blog/large-language-modules-based-dasher-support-automation/
OpenTelemetry conventions for generative AI: https://github.com/open-telemetry/semantic-conventions-genai
People + AI Guidebook, Google: https://pair.withgoogle.com/guidebook/
Models: https://huggingface.co/HuggingFaceTB/SmolLM2-360M, https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2, https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct

Voice: Kokoro (Apache 2.0). The narration is a synthetic voice.

**Tags:** LLM design patterns, prompt caching, semantic cache, guardrails, prompt injection, LLM observability, OpenTelemetry, user feedback, defensive UX, AI engineering, LLM in production
