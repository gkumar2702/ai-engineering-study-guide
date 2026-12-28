# Study guide, week 11: Frameworks

**22–28 March 2027** · [Topic file](../11-frameworks.md) · [All study guides](README.md) · [Dated plan](../STUDY_GUIDE.md#dated-plan-11-january-to-11-april-2027)

By Sunday you should be able to:

- decide whether a framework is needed at all
- say what a checkpointer guarantees and what it does not
- compare LangGraph, DBOS and Temporal for long-running work
- spot default settings that hurt retrieval

Before session 4, install `code/11_frameworks/requirements.txt` in a separate virtual environment. The first Temporal run downloads its dev server.

## The week in 7–10 AM mornings

| Day | Session | Time |
| --- | --- | --- |
| Mon | [1. Concepts](#1-concepts) | 2 h |
| Tue | [2. Depth and videos](#2-depth-and-videos) | up to 3 h |
| Wed | [3. MOOC part](#3-mooc-part) | 2 h |
| Thu | [4. Code and exercises](#4-code-and-exercises) | 2.5 h |
| Fri | [5. Questions](#5-questions), [6. Revision and case study](#6-revision-and-case-study) | 2.5 h |
| Sat | [7. Build project](#7-build-project) | 3 h |
| Sun | [8. Close the week](#8-close-the-week), then catch up | 0.5 h |

The time left in each morning is for catching up and for questions you marked ✗.

## 1. Concepts

- [ ] Watch first: [OpenAI: Build Hour, Agents SDK](https://www.youtube.com/watch?v=tK32trvj_b4) (48 min) or the [Claude Agent SDK workshop](https://www.youtube.com/watch?v=TqC1qOfiVcQ)
- [ ] Cover the "What is true" column of [Common misconceptions](../11-frameworks.md#common-misconceptions) and answer each one
- [ ] Read [11.1 Do you need a framework?](../11-frameworks.md#111-do-you-need-a-framework)
- [ ] Read [11.3 Key concepts](../11-frameworks.md#113-key-concepts). Write down each term you can't explain in one sentence
- [ ] Watch the lesson video: [AI Agent Frameworks, Tested: LangGraph, LlamaIndex, DBOS, Temporal, Agents SDK, DSPy](https://youtu.be/xHJjDcJO0Eo) (33 min)

## 2. Depth and videos

- [ ] Read [the hardest idea](../11-frameworks.md#the-hardest-idea-explained): "What a checkpointer guarantees, and what it doesn't"
- [ ] Read [11.2 The landscape by layer](../11-frameworks.md#112-the-landscape-by-layer)
- [ ] Read [11.4 LangChain and LangGraph](../11-frameworks.md#114-langchain-and-langgraph)
- [ ] Read [11.5 LlamaIndex and Haystack](../11-frameworks.md#115-llamaindex-and-haystack)
- [ ] Read [11.6 Agent SDKs and multi-agent frameworks](../11-frameworks.md#116-agent-sdks-and-multi-agent-frameworks)
- [ ] Read [11.7 DSPy and prompt optimization](../11-frameworks.md#117-dspy-and-prompt-optimization)
- [ ] Read [11.8 Models, serving and vector stores](../11-frameworks.md#118-models-serving-and-vector-stores)
- [ ] Read [11.9 Observability and protocols](../11-frameworks.md#119-observability-and-protocols)
- [ ] Read [11.10 Choosing a framework](../11-frameworks.md#1110-choosing-a-framework)
- [ ] Videos: Connor Shorten, DSPy (54 min). Links are in [Read and watch](../11-frameworks.md#1111-read-and-watch)

## 3. MOOC part

- [ ] [Berkeley LLM Agents, Fall 2024: the framework lecture you need](../11-frameworks.md#moocs-full-online-courses) (about 2 h). Lecture details are in the [MOOC plan](../STUDY_GUIDE.md#moocs-weekly-parts-and-full-courses)

## 4. Code and exercises

Run each script, compare your output with the page, change one parameter and predict the result first.

- [ ] [11.13.1 One retrieval task in three frameworks](../11-frameworks.md#11131-one-retrieval-task-in-three-frameworks)
- [ ] [11.13.2 LangGraph: crash, resume, retry, fork](../11-frameworks.md#11132-langgraph-crash-resume-retry-fork)
- [ ] [11.13.3 OpenAI Agents SDK with a scripted model](../11-frameworks.md#11133-openai-agents-sdk-with-a-scripted-model)
- [ ] [11.13.4 DSPy signatures and optimizers](../11-frameworks.md#11134-dspy-signatures-and-optimizers)
- [ ] [11.13.5 Import time and per-call overhead](../11-frameworks.md#11135-import-time-and-per-call-overhead)
- [ ] [11.13.6 Tests](../11-frameworks.md#11136-tests)
- [ ] [11.13.7 The same flow on DBOS and Temporal](../11-frameworks.md#11137-the-same-flow-on-dbos-and-temporal)
- [ ] Run `pytest -q` in `code/11_frameworks`
- [ ] [Exercise 1](../11-frameworks.md#exercises): By hand: what the embedder sees, and what fits in the budget
- [ ] [Exercise 2](../11-frameworks.md#exercises): Change a script: the durability mode

## 5. Questions

Answer aloud before you open each one, and mark it ✓, partly or ✗. **★** marks a checkpoint question; do these first, then the ones marked **new**. If you run out of time, leave the rest for revision.

**[Choosing and using frameworks](../11-frameworks.md#choosing-and-using-frameworks)**

- [ ] Q1. When would you use a framework like LangGraph, and when plain code? ★
- [ ] Q2. What are the costs of using an LLM framework?
- [ ] Q3. You inherit a LangChain application that is hard to debug. What do you do?
- [ ] Q4. How do you avoid lock-in to one framework or one model provider?
- [ ] Q5. Would you use an LLM to predict customer churn from account data?

**[LangChain and LangGraph](../11-frameworks.md#langchain-and-langgraph)**

- [ ] Q6. What is the difference between LangChain and LangGraph?
- [ ] Q7. How does LangGraph's checkpointing work, and what happens when the process crashes? ★
- [ ] Q8. How do you add human approval to a LangGraph agent, and what is the common bug?
- [ ] Q9. How do parallel branches work in LangGraph, and what is a reducer for?
- [ ] Q10. How do you stop a LangGraph agent from looping forever?

**[RAG frameworks](../11-frameworks.md#rag-frameworks)**

- [ ] Q11. What does LlamaIndex give you over writing RAG yourself?
- [ ] Q12. Your RAG system built with framework defaults retrieves poorly. Where do you look first?
- [ ] Q13. Why can a top-k hit rate be misleading when comparing chunking strategies?
- [ ] Q14. LlamaIndex, LangChain or Haystack for a production RAG service?
- [ ] Q15. What is DSPy, and when would you use it?

**[Agent SDKs and multi-agent systems](../11-frameworks.md#agent-sdks-and-multi-agent-systems)**

- [ ] Q16. Compare the OpenAI Agents SDK, Claude Agent SDK and LangGraph. ★
- [ ] Q17. What is the difference between a handoff and an agent used as a tool?
- [ ] Q18. Guardrails in agent SDKs: parallel or blocking?
- [ ] Q19. When are multi-agent frameworks like CrewAI worth it?
- [ ] Q20. What problems do MCP and A2A solve, and how do they relate to frameworks?

**[Production](../11-frameworks.md#production)**

- [ ] Q21. How do you test an agent built with a framework without calling a real model?
- [ ] Q22. How do you deploy a LangGraph agent that waits days for human approval?
- [ ] Q23. How do you upgrade framework versions safely?
- [ ] Q24. How do you observe an agent in production?
- [ ] Q25. Design the stack for a document Q&A agent with approval for actions. ★

**[Structured output and choosing for analysis work](../11-frameworks.md#structured-output-and-choosing-for-analysis-work)**

- [ ] Q26. How do you get reliable JSON out of an LLM, and what do frameworks add? **new**
- [ ] Q27. A teammate wants to use LangChain to classify 2,000 survey responses in a notebook. What do you recommend? **new**

**[Durable execution engines](../11-frameworks.md#durable-execution-engines)**

- [ ] Q28. For a long-running agent, when would you use LangGraph checkpoints, DBOS or Temporal? **new**
- [ ] Q29. Temporal and DBOS require deterministic workflow code. What does that mean, and what breaks if it isn't? **new**

## 6. Revision and case study

- [ ] Answer again last week's questions marked partly or ✗ (30 min)
- [ ] Read the case study [Anthropic and Cognition: one agent or several](../case-studies.md#anthropic-and-cognition-one-agent-or-several)
- [ ] Say its 60-second answer aloud without reading

## 7. Build project

- [ ] [The same document Q&A agent, with and without a framework](../11-frameworks.md#1114-build-project). Build the smallest version that works and measure one thing

## 8. Close the week

- [ ] [Exercise 3](../11-frameworks.md#exercises), aloud in 15 minutes: Design: pick the stack for an analytics assistant
- [ ] The [check questions](../11-frameworks.md#how-to-check-understanding), aloud
- [ ] Add anything you couldn't answer to your revision list

## If you only have three hours

Watch the first video, read [11.3 Key concepts](../11-frameworks.md#113-key-concepts) and [the hardest idea](../11-frameworks.md#the-hardest-idea-explained), then answer Q1, Q7, Q16, Q25 and the check questions.

---

[← Week 10](10-backend.md) · [All study guides](README.md) · [Week 12 →](12-interpretability.md)
