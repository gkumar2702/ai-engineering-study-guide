# Study guide, week 7: AI security

**22–28 February 2027** · [Topic file](../07-ai-security.md) · [All study guides](README.md) · [Dated plan](../STUDY_GUIDE.md#dated-plan-11-january-to-11-april-2027)

By Sunday you should be able to:

- explain why prompt injection has no complete fix inside the model
- apply the lethal trifecta and the Rule of Two to a design
- limit what a tricked agent can do, with narrow grants and approvals
- keep poisoned memories from causing an action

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

- [ ] Watch first: [IBM: What is a prompt injection attack?](https://www.youtube.com/watch?v=jrHRe9lSqqA) (11 min)
- [ ] Cover the "What is true" column of [Common misconceptions](../07-ai-security.md#common-misconceptions) and answer each one
- [ ] Read [7.1 Threat model](../07-ai-security.md#71-threat-model)
- [ ] Read [7.3 Key concepts](../07-ai-security.md#73-key-concepts). Write down each term you can't explain in one sentence
- [ ] Watch the lesson video: [AI Security Explained: Prompt Injection, Data Leaks and Safe AI Agents](https://youtu.be/PeimmbL8Pc0) (28 min)

## 2. Depth and videos

- [ ] Read [the hardest idea](../07-ai-security.md#the-hardest-idea-explained): "Why prompt injection can't be fixed inside the model, and where guarantees come from"
- [ ] Read [7.2 OWASP Top 10 for LLM applications](../07-ai-security.md#72-owasp-top-10-for-llm-applications)
- [ ] Read [7.4 Prompt injection](../07-ai-security.md#74-prompt-injection)
- [ ] Read [7.5 Jailbreaks and content moderation](../07-ai-security.md#75-jailbreaks-and-content-moderation)
- [ ] Read [7.6 Protecting data](../07-ai-security.md#76-protecting-data)
- [ ] Read [7.7 Securing agents and MCP](../07-ai-security.md#77-securing-agents-and-mcp)
- [ ] Read [7.8 Poisoning and supply chain](../07-ai-security.md#78-poisoning-and-supply-chain)
- [ ] Read [7.9 Red teaming, monitoring and audit](../07-ai-security.md#79-red-teaming-monitoring-and-audit)
- [ ] Videos: Simon Willison (12 min); IBM, securing agents (10 min). Links are in [Read and watch](../07-ai-security.md#710-read-and-watch)

## 3. MOOC part

- [ ] [Berkeley Understanding LLMs: Carlini on LLM security; Microsoft labs 1 and 6](../07-ai-security.md#moocs-full-online-courses) (about 2 h). Lecture details are in the [MOOC plan](../STUDY_GUIDE.md#moocs-weekly-parts-and-full-courses)

## 4. Code and exercises

Run each script, compare your output with the page, change one parameter and predict the result first.

- [ ] [7.12.1 Breaking and defending a toy agent](../07-ai-security.md#7121-breaking-and-defending-a-toy-agent)
- [ ] [7.12.2 Access control in retrieval](../07-ai-security.md#7122-access-control-in-retrieval)
- [ ] [7.12.3 Security regression tests](../07-ai-security.md#7123-security-regression-tests)
- [ ] [7.12.4 Screening tool output with a small model](../07-ai-security.md#7124-screening-tool-output-with-a-small-model)
- [ ] Run `pytest -q` in `code/07_security`
- [ ] [Exercise 1](../07-ai-security.md#exercises): By hand: an injection classifier at a low base rate
- [ ] [Exercise 2](../07-ai-security.md#exercises): Change a script: reintroduce a bug and see what catches it

## 5. Questions

Answer aloud before you open each one, and mark it ✓, partly or ✗. **★** marks a checkpoint question; do these first, then the ones marked **new**. If you run out of time, leave the rest for revision.

**[Prompt injection](../07-ai-security.md#prompt-injection)**

- [ ] Q1. What is prompt injection, and why is it hard to fix? ★
- [ ] Q2. What is the difference between direct and indirect prompt injection?
- [ ] Q3. Explain the lethal trifecta. ★
- [ ] Q4. How would you defend an email assistant against prompt injection? ★
- [ ] Q5. Can you stop prompt injection with a better system prompt or a classifier?
- [ ] Q6. How can data leave through a markdown image?
- [ ] Q7. Describe design patterns that make agents resistant to injection.

**[Jailbreaks and moderation](../07-ai-security.md#jailbreaks-and-moderation)**

- [ ] Q8. What is a jailbreak, and how does it differ from prompt injection?
- [ ] Q9. How would you add content moderation to an LLM product?
- [ ] Q10. Users extracted your system prompt. How bad is that?

**[Data protection](../07-ai-security.md#data-protection)**

- [ ] Q11. How do you enforce access control in a RAG system? ★
- [ ] Q12. Where can private data leak in an LLM application, apart from the answer?
- [ ] Q13. How do you redact PII before sending text to an LLM?
- [ ] Q14. How should secrets be handled in an LLM agent?
- [ ] Q15. What is improper output handling, and how do you prevent it?

**[Agents and MCP](../07-ai-security.md#agents-and-mcp)**

- [ ] Q16. How do you apply least privilege to an agent?
- [ ] Q17. When should an agent ask a human for approval?
- [ ] Q18. How do you sandbox code that an agent writes?
- [ ] Q19. What are the security risks of connecting third-party MCP servers?
- [ ] Q20. How do you make sure an agent only accesses the current user's data?

**[Poisoning, red teaming and operations](../07-ai-security.md#poisoning-red-teaming-and-operations)**

- [ ] Q21. What is data poisoning, and how do you defend against it?
- [ ] Q22. How would you red-team an LLM application?
- [ ] Q23. What should an audit log for an AI agent contain?
- [ ] Q24. What are supply-chain risks for LLM applications?
- [ ] Q25. Someone is running up your LLM bill through your public endpoint. What do you do?

**[Measuring defences and analytics agents](../07-ai-security.md#measuring-defences-and-analytics-agents)**

- [ ] Q26. How do you measure whether your prompt-injection defences work? **new**
- [ ] Q27. How do you secure a text-to-SQL or analytics agent over the company warehouse? **new**

**[Delegated permission and memory](../07-ai-security.md#delegated-permission-and-memory)**

- [ ] Q28. What is the confused deputy problem, and how do capability-based permissions help? **new**
- [ ] Q29. How can an attacker poison an agent's memory, and how do you limit the damage? **new**

## 6. Revision and case studies

- [ ] Answer again last week's questions marked partly or ✗ (30 min)
- [ ] Read the case study [Meta: the Agents Rule of Two](../case-studies.md#meta-the-agents-rule-of-two)
- [ ] Read the case study [Stripe: coding agents without approval prompts](../case-studies.md#stripe-minions-coding-agents-without-approval-prompts)
- [ ] Say one 60-second answer aloud without reading

## 7. Build project

- [ ] [Break your own agent, then guard it](../07-ai-security.md#713-build-project). Build the smallest version that works and measure one thing

## 8. Close the week

- [ ] [Exercise 3](../07-ai-security.md#exercises), aloud in 15 minutes: Design: a meeting-prep assistant
- [ ] The [check questions](../07-ai-security.md#how-to-check-understanding), aloud
- [ ] Add anything you couldn't answer to your revision list

## If you only have three hours

Watch the first video, read [7.3 Key concepts](../07-ai-security.md#73-key-concepts) and [the hardest idea](../07-ai-security.md#the-hardest-idea-explained), then answer Q1, Q3, Q4, Q11 and the check questions.

---

[← Week 6](06-ai-system-design.md) · [All study guides](README.md) · [Week 8 →](08-deployment.md)
