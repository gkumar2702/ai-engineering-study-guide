# YouTube text

**Title:** AI Security Explained: Prompt Injection, Data Leaks and Safe AI Agents

**Description:**

An AI assistant reads an email from a stranger, and sends the customer list to an attacker. This lesson explains why that is possible, and how to design a system where a tricked model can't do much damage. You'll see an attack measured on a real open model, why a filter that finds 95% of the attacks isn't enough, which layers of defence still work when the model is fooled, how data leaks through search, caches and logs, what can go wrong with tools from other people, and how to test your own system.

It helps to know the earlier lessons on retrieval (RAG), agents, evals and design patterns.

Lesson 7 of 12. All lessons in order: https://www.youtube.com/playlist?list=PLIggSWRWr4Yc
Study guide with notes, code and tests: https://github.com/gkumar2702/ai-engineering-study-guide

Chapters:
0:00 What can go wrong?
1:46 Why the model can be tricked
3:53 An attack on a real model
6:53 Can you filter attacks?
9:03 Three dangerous abilities
10:54 Layers of defence
14:53 Separate reading from acting
16:33 Protecting data
19:19 Tools, memory, and models from others
22:03 Jailbreaks
23:30 Attack your own system
26:04 The whole system and recap

The attack test was made for this lesson with a small open model, Qwen2.5-1.5B-Instruct: 5 questions, 4 kinds of attacks, 10 random answers for each, with two prompts. Larger models usually resist better, so measure your own system. The comparison of right answers leaves out one of the five questions, which this small model mostly got wrong even without an attack. The layers of defence are tested with a program in place of a real model. It obeys every instruction, to show the worst case. The filter example with one million emails is a calculation with assumed numbers. All attack addresses end in .example and don't exist.

Sources:
OWASP Top 10 for LLM Applications 2026: https://genai.owasp.org/top-10-for-llm-applications-2026/
The lethal trifecta, Simon Willison: https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/
Agents Rule of Two, Meta: https://ai.meta.com/blog/practical-ai-agent-security/
Mitigate jailbreaks and prompt injections, Claude documentation: https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/mitigate-jailbreaks
Design patterns against prompt injection (Beurer-Kellner et al.): https://arxiv.org/abs/2506.08837
CaMeL (Debenedetti et al.): https://arxiv.org/abs/2503.18813
AgentDojo (Debenedetti et al.): https://arxiv.org/abs/2406.13352
Tool poisoning, Invariant Labs: https://invariantlabs.ai/blog/mcp-security-notification-tool-poisoning-attacks
MCP security best practices: https://modelcontextprotocol.io/specification/latest/basic/security_best_practices
Poisoning with 250 documents (Souly et al.): https://arxiv.org/abs/2510.07192
Summary of the poisoning study, Anthropic: https://www.anthropic.com/research/small-samples-poison
Next-generation Constitutional Classifiers, Anthropic: https://www.anthropic.com/research/next-generation-constitutional-classifiers
Model used in the test: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct

Voice: Kokoro (Apache 2.0). The narration is a synthetic voice.

**Tags:** AI security, prompt injection, LLM security, AI agents, OWASP Top 10 LLM, lethal trifecta, MCP security, tool poisoning, jailbreak, red teaming, RAG access control, AI engineering
