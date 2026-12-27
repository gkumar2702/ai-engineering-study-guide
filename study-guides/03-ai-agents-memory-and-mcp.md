# Study guide, week 3: AI agents, memory and MCP

**25–31 January 2027** · [Topic file](../03-ai-agents-memory-and-mcp.md) · [All study guides](README.md) · [Dated plan](../STUDY_GUIDE.md#dated-plan-11-january-to-11-april-2027)

By Sunday you should be able to:

- decide between a workflow and an agent, and defend the choice
- list the guards an agent loop needs in code
- handle a failed step, a stale approval, a payment that timed out and two agents writing at once
- explain MCP and its security risks

**This week is different.** The Kaggle intensive runs 25–29 January and replaces the MOOC part and the build project. The build project moves to week 13. Optional reading: [Dropbox Dash: fewer tools](../case-studies.md#dropbox-dash-fewer-tools).

## The week in 7–10 AM mornings

| Day | Session | Time |
| --- | --- | --- |
| Mon | Kaggle intensive; [1. Concepts](#1-concepts) | 2 h for session 1 |
| Tue | Kaggle intensive; [2. Depth and videos](#2-depth-and-videos) | up to 3 h for session 2 |
| Wed–Fri | Kaggle intensive and its assignments |  |
| Sat | [4. Code and exercises](#4-code-and-exercises) | 2.5 h |
| Sun | [5. Questions](#5-questions), [6. Revision and practice](#6-revision-and-practice), [8. Close the week](#8-close-the-week) | 3 h |

If the livestream clashes with the morning, keep the study block and watch the recording. Move anything you miss to week 4's spare time.

## 1. Concepts

- [ ] Watch first: [ByteByteGo: What are AI agents really about?](https://www.youtube.com/watch?v=eHEHE2fpnWQ) (5 min)
- [ ] Cover the "What is true" column of [Common misconceptions](../03-ai-agents-memory-and-mcp.md#common-misconceptions) and answer each one
- [ ] Read [3.1 Workflows vs agents](../03-ai-agents-memory-and-mcp.md#31-workflows-vs-agents)
- [ ] Read [3.3 Key concepts](../03-ai-agents-memory-and-mcp.md#33-key-concepts). Write down each term you can't explain in one sentence
- [ ] Watch the lesson video: [AI Agents Explained: Tools, MCP, Memory, Safe Actions and robots.txt](https://youtu.be/bmxkaaWjA6M) (34 min)

## 2. Depth and videos

- [ ] Read [the hardest idea](../03-ai-agents-memory-and-mcp.md#the-hardest-idea-explained): "Idempotency: why a retried tool call can refund a customer twice"
- [ ] Read [3.2 The agent loop](../03-ai-agents-memory-and-mcp.md#32-the-agent-loop)
- [ ] Read [3.4 MCP on one page](../03-ai-agents-memory-and-mcp.md#34-mcp-on-one-page)
- [ ] Read [3.5 Memory and state](../03-ai-agents-memory-and-mcp.md#35-memory-and-state)
- [ ] Read [3.6 Agents and crawlers on the web](../03-ai-agents-memory-and-mcp.md#36-agents-and-crawlers-on-the-web)
- [ ] Videos: Barry Zhang, effective agents (15 min); Andrew Ng, agentic workflows (13 min); IBM, What is MCP (4 min). Links are in [Read and watch](../03-ai-agents-memory-and-mcp.md#37-read-and-watch)

## 3. MOOC part

Skipped this week for the Kaggle intensive. Later, if you have time: [Agentic AI (Andrew Ng) modules 1 and 3](../03-ai-agents-memory-and-mcp.md#moocs-full-online-courses) (about 2 h). Lecture details are in the [MOOC plan](../STUDY_GUIDE.md#moocs-weekly-parts-and-full-courses)

## 4. Code and exercises

Run each script, compare your output with the page, change one parameter and predict the result first.

- [ ] [3.9.1 A tool-calling agent loop with guards](../03-ai-agents-memory-and-mcp.md#391-a-tool-calling-agent-loop-with-guards)
- [ ] [3.9.2 An MCP server and a client that calls it](../03-ai-agents-memory-and-mcp.md#392-an-mcp-server-and-a-client-that-calls-it)
- [ ] [3.9.3 Short-term compaction and long-term memory](../03-ai-agents-memory-and-mcp.md#393-short-term-compaction-and-long-term-memory)
- [ ] [3.9.4 Checkpoints and human approval with LangGraph](../03-ai-agents-memory-and-mcp.md#394-checkpoints-and-human-approval-with-langgraph)
- [ ] [3.9.5 robots.txt by RFC 9309, with AI usage preferences](../03-ai-agents-memory-and-mcp.md#395-robotstxt-by-rfc-9309-with-ai-usage-preferences)
- [ ] [3.9.6 A well-behaved web agent with llms.txt](../03-ai-agents-memory-and-mcp.md#396-a-well-behaved-web-agent-with-llmstxt)
- [ ] [3.9.7 Verifying bots: IP ranges and Web Bot Auth](../03-ai-agents-memory-and-mcp.md#397-verifying-bots-ip-ranges-and-web-bot-auth)
- [ ] [3.9.8 Tests for 3.9.5–3.9.7](../03-ai-agents-memory-and-mcp.md#398-tests-for-395397)
- [ ] [3.9.9 Sagas, stale approvals, unknown outcomes and races](../03-ai-agents-memory-and-mcp.md#399-sagas-stale-approvals-unknown-outcomes-and-races)
- [ ] [3.9.10 Rules that survive compaction, and memories that expire](../03-ai-agents-memory-and-mcp.md#3910-rules-that-survive-compaction-and-memories-that-expire) (do this in week 5)
- [ ] Run `pytest -q` in `code/03_agents`
- [ ] [Exercise 1](../03-ai-agents-memory-and-mcp.md#exercises): By hand: which rule wins?
- [ ] [Exercise 2](../03-ai-agents-memory-and-mcp.md#exercises): Change a script: tune the memory thresholds

## 5. Questions

Answer aloud before you open each one, and mark it ✓, partly or ✗. **★** marks a checkpoint question; do these first, then the ones marked **new**. If you run out of time, leave the rest for revision.

**[Design](../03-ai-agents-memory-and-mcp.md#design)**

- [ ] Q1. What is an agent, how is it different from a workflow, and when should you not build one? ★
- [ ] Q2. Walk me through an agent loop. What stop conditions do you need? ★
- [ ] Q3. Explain ReAct. How does it compare with plan-and-execute?
- [ ] Q4. When does reflection or an evaluator-optimizer loop help, and when does it waste money?
- [ ] Q5. How do you design good tools for an agent?
- [ ] Q6. The agent has 200 tools available. What problems does that cause, and how do you handle it?

**[Multi-agent systems and protocols](../03-ai-agents-memory-and-mcp.md#multi-agent-systems-and-protocols)**

- [ ] Q7. When does a multi-agent system beat a single agent? What does it cost?
- [ ] Q8. Orchestrator-worker vs handoffs: how do they differ?
- [ ] Q9. What is MCP, and what problem does it solve? ★
- [ ] Q10. MCP vs plain function calling vs A2A?
- [ ] Q11. What are the security risks of connecting MCP servers to an agent?

**[Memory and context](../03-ai-agents-memory-and-mcp.md#memory-and-context)**

- [ ] Q12. Design memory for a personal assistant agent.
- [ ] Q13. What is context engineering, and why does it matter more than prompt engineering for agents?
- [ ] Q14. The agent's context is filling up during a long task. What do you do?
- [ ] Q15. What are agent skills, and how do they differ from tools?

**[Reliability and production](../03-ai-agents-memory-and-mcp.md#reliability-and-production)**

- [ ] Q16. A tool call fails and the agent keeps retrying it in a loop. What do you do?
- [ ] Q17. How do you make a long-running agent survive crashes and long pauses?
- [ ] Q18. Where do you put humans in the loop?
- [ ] Q19. How do you evaluate an agent?
- [ ] Q20. Agents are slow and expensive. How do you reduce cost and latency?
- [ ] Q21. How does computer use work, and what are its risks?
- [ ] Q22. LangGraph, OpenAI Agents SDK, CrewAI, or no framework: how do you choose?
- [ ] Q23. Design a customer-support agent that can look up orders and issue refunds. ★

**[Agents and crawlers on the web](../03-ai-agents-memory-and-mcp.md#agents-and-crawlers-on-the-web)**

- [ ] Q24. A robots.txt has <code>Disallow: /docs/</code> followed by <code>Allow: /docs/public/</code> in the <code>*</code> group. May GPTBot fetch /docs/public/api.html? Why might your Python crawler say no?
- [ ] Q25. A publisher wants to appear in AI search answers but stay out of training sets. What do you configure?
- [ ] Q26. You are building a crawler that ingests public documentation into a RAG index. What makes it well behaved? ★
- [ ] Q27. What is llms.txt? Would you add one to a product's documentation site?
- [ ] Q28. 30% of your site's traffic claims to be GPTBot or ClaudeBot. How do you tell real bots from fakes, and what does Web Bot Auth add?

**[Protocol changes and testing](../03-ai-agents-memory-and-mcp.md#protocol-changes-and-testing)**

- [ ] Q29. What changed in MCP's 2026-07-28 revision, and what does a stateless protocol mean for a team running a remote MCP server? **new**
- [ ] Q30. How do you test an agent whose tools have real side effects? **new**

**[Actions with side effects](../03-ai-agents-memory-and-mcp.md#actions-with-side-effects)**

- [ ] Q31. An agent booked the flight, then the hotel booking failed. What should happen? **new**
- [ ] Q32. A refund was approved yesterday and runs today. What do you check first? **new**
- [ ] Q33. A payment call timed out and the tool has no idempotency key. What do you do? **new**
- [ ] Q34. Two agents work on the same account at once. What can go wrong? **new**

**[Context, memory and completion](../03-ai-agents-memory-and-mcp.md#context-memory-and-completion)**

- [ ] Q35. The user said "don't delete anything until I confirm", and after compaction the agent deleted files. Why, and how do you prevent it? **new**, week 5
- [ ] Q36. How does an agent know that something it remembers is no longer true? **new**, week 5
- [ ] Q37. The agent says the task is complete. How does your system know? **new**, week 5
- [ ] Q38. How would you find out whether your agent suffers from context rot? **new**

## 6. Revision and practice

- [ ] Answer again last week's questions marked partly or ✗ (30 min)
- [ ] 8–10 questions from the [practice sets](../03-ai-agents-memory-and-mcp.md#practice-questions-online) (30 min)

## 7. Build project

Moved to week 13: [An agent that books a meeting through a calendar tool](../03-ai-agents-memory-and-mcp.md#310-build-project). Build the smallest version that works and measure one thing

## 8. Close the week

- [ ] [Exercise 3](../03-ai-agents-memory-and-mcp.md#exercises), aloud in 15 minutes: Design: an analytics agent over the data warehouse
- [ ] The [check questions](../03-ai-agents-memory-and-mcp.md#how-to-check-understanding), aloud
- [ ] Add anything you couldn't answer to your revision list

## If you only have three hours

Watch the first video, read [3.3 Key concepts](../03-ai-agents-memory-and-mcp.md#33-key-concepts) and [the hardest idea](../03-ai-agents-memory-and-mcp.md#the-hardest-idea-explained), then answer Q1, Q2, Q9, Q23, Q26 and the check questions.

---

[← Week 2](02-rag-and-retrieval-metrics.md) · [All study guides](README.md) · [Week 4 →](04-evals.md)
