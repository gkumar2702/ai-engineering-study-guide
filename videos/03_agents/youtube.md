# YouTube text

**Title:** AI Agents Explained: Tools, MCP, Memory, Safe Actions and robots.txt

**Description:**

An agent says "your refund is on its way", but no refund was made. For another customer, it refunds the same order twice. How can both happen, and which code prevents it? This lesson builds an agent step by step: the loop, limits, approvals, tool design, the Model Context Protocol (MCP), context and memory. It then covers idempotency keys, sagas, stale approvals, several agents, checkpoints, tests, security and cost. The last part is about agents and crawlers on the web: how to read robots.txt correctly, usage preferences, llms.txt, and how a site can check that a bot is real.

You need two ideas from the earlier lessons: tool calling (lesson 1) and embeddings (lesson 2).

Lesson 3 of 12. All lessons in order: https://www.youtube.com/playlist?list=PLIggSWRWr4Yc
Study guide with notes, code and tests: https://github.com/gkumar2702/ai-engineering-study-guide

Chapters:
0:00 What an agent is
2:43 The agent loop
5:31 Guards and limits
8:05 Designing tools
10:43 MCP: a standard for tools
13:30 Context and memory
17:37 Actions that change something
21:20 Agents in production
24:57 Crawlers and robots.txt
28:35 A well-behaved agent on the web
32:32 Common mistakes and recap

The tool and memory experiments in chapters 4 and 6 are real output from Qwen2.5-1.5B-Instruct (Apache 2.0), a small model, on 10 to 20 short tasks each. The summaries were labelled by hand. They are an illustration, not a benchmark, and a larger model may behave differently. The bot log in chapter 10 is simulated, and the web page is from a small test site. Slides marked "example", "simulation" or "calculated" are not measurements. The MCP version and the documentation of other products were checked in December 2026 and may change.

Sources:
Building effective agents, Anthropic: https://www.anthropic.com/engineering/building-effective-agents
ReAct: https://arxiv.org/abs/2210.03629
Writing effective tools for agents, Anthropic: https://www.anthropic.com/engineering/writing-tools-for-agents
Model Context Protocol, announcement: https://www.anthropic.com/news/model-context-protocol
Model Context Protocol, specification: https://modelcontextprotocol.io/specification/2026-07-28
A2A protocol: https://a2a-protocol.org/latest/
Context Rot, Chroma: https://research.trychroma.com/context-rot
Governance Decay: https://arxiv.org/abs/2606.22528
Idempotent requests, Stripe: https://docs.stripe.com/api/idempotent_requests
How we built our multi-agent research system, Anthropic: https://www.anthropic.com/engineering/multi-agent-research-system
τ-bench (pass^k): https://arxiv.org/abs/2406.12045
robots.txt, RFC 9309: https://www.rfc-editor.org/rfc/rfc9309.html
How Google reads robots.txt: https://developers.google.com/crawling/docs/robots-txt/robots-txt-spec
OpenAI's bots: https://developers.openai.com/api/docs/bots
Anthropic's bots: https://support.claude.com/en/articles/8896518-does-anthropic-crawl-data-from-the-web-and-how-can-site-owners-block-the-crawler
Perplexity's bots: https://docs.perplexity.ai/guides/bots
Python's parser, the change of May 2026: https://github.com/python/cpython/issues/138907
Content signals, Cloudflare: https://blog.cloudflare.com/content-signals-policy/
Content-Usage, IETF draft: https://datatracker.ietf.org/doc/draft-ietf-aipref-attach/
llms.txt: https://llmstxt.org/
Web Bot Auth, IETF draft: https://datatracker.ietf.org/doc/draft-ietf-webbotauth-httpsig-protocol/
Cloudflare and AI crawlers, July 2025: https://www.cloudflare.com/press-releases/2025/cloudflare-just-changed-how-ai-crawlers-scrape-the-internet-at-large/
The lethal trifecta, Simon Willison: https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/
Model used: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct

The narration is computer-generated (Kokoro).

**Tags:** AI agents, agentic AI, MCP, Model Context Protocol, tool calling, function calling, agent memory, context engineering, idempotency, multi-agent, ReAct, robots.txt, web crawler, llms.txt, AI engineering, LLM
