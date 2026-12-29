# YouTube text

**Title:** AI Agent Frameworks, Tested: LangGraph, LlamaIndex, DBOS, Temporal, Agents SDK, DSPy

**Description:**

What does a framework do for you, and what does it hide? This lesson builds a refund assistant for an online shop and tests the frameworks on the way. You see an agent loop in plain Python, the prompt that a framework really sends, default values that cut off most of your text, a workflow as a graph, what happens when the program is killed in the middle of a refund, why an approval step can send its email twice, how LangGraph, DBOS and Temporal continue after a crash, why a refund still needs a key, how two agents work together, why a check for card numbers can come too late, and whether an optimizer really improves a prompt. At the end: five questions that help you choose.

It helps to know lesson 3 (agents) and lesson 10 (backend).

Lesson 11 of 12. All lessons in order: https://www.youtube.com/playlist?list=PLIggSWRWr4Yc
Study guide with notes, code and tests: https://github.com/gkumar2702/ai-engineering-study-guide

Chapters:
0:00 What is a framework?
1:54 First, without one
4:06 The map
6:17 What it hides: the prompt
8:48 What it hides: the defaults
11:56 A graph with state
14:17 The process dies
16:35 A human decides
19:03 Three ways to survive
22:47 Agent SDKs
25:39 Prompts from code
28:50 Choosing, and a recap

The tests were made for this lesson on one laptop (Apple M3, 8 GB) in December 2026, with LangGraph 1.3.3, LlamaIndex 0.14.26, OpenAI Agents SDK 0.27.0, DSPy 3.5.0, DBOS 3.9.0 and Temporal's Python SDK 1.38.0. Frameworks change quickly, so your version can behave differently. In most tests, a script plays the model. The search test uses all-MiniLM-L6-v2, and the prompt test uses Qwen2.5-1.5B-Instruct. The search test has 32 questions, and the prompt test has 60 messages, so small differences can be chance. The shop, its orders and its customers are invented. This video isn't sponsored, and it isn't connected with any of the companies.

Sources:
Building effective agents (Anthropic): https://www.anthropic.com/engineering/building-effective-agents
LangGraph, interrupts: https://docs.langchain.com/oss/python/langgraph/interrupts
LangGraph, persistence: https://docs.langchain.com/oss/python/langgraph/persistence
LangChain agents are built on LangGraph: https://docs.langchain.com/oss/python/langchain/overview
DBOS workflows: https://docs.dbos.dev/python/tutorials/workflow-tutorial
Temporal, activities and idempotency: https://docs.temporal.io/activity-definition
Temporal, limits: https://docs.temporal.io/workflow-execution/limits
OpenAI Agents SDK, guardrails: https://openai.github.io/openai-agents-python/guardrails/
OpenAI Agents SDK, tracing: https://openai.github.io/openai-agents-python/tracing/
Claude Agent SDK: https://code.claude.com/docs/en/agent-sdk/overview
Microsoft Agent Framework: https://learn.microsoft.com/en-us/agent-framework/overview/
AutoGen (archived): https://github.com/microsoft/autogen
LlamaIndex: https://developers.llamaindex.ai/python/framework/
DSPy: https://dspy.ai/
all-MiniLM-L6-v2 (limit of 256 tokens): https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
Package versions: https://pypi.org/

Voice: Kokoro (Apache 2.0). The narration is a synthetic voice.

**Tags:** AI agents, agent frameworks, LangGraph, LangChain, LlamaIndex, OpenAI Agents SDK, Claude Agent SDK, DSPy, DBOS, Temporal, durable execution, human in the loop, guardrails, prompt optimization, AI engineering
