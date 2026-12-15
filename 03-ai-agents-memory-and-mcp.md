# 3. AI agents, memory and MCP

An agent is an LLM running in a loop: it picks a tool, reads the result, and decides the next step until it reaches an answer or a stop condition. Interviews test four things: when an agent is the right design instead of a fixed workflow, how the loop is controlled (tools, stop conditions, approvals, state), how context and memory are managed, and how MCP connects agents to tools.

[← Back to contents](README.md) · Previous: [← 2. RAG and retrieval metrics](02-rag-and-retrieval-metrics.md) · Next: [4. Evals →](04-evals.md)

## Contents

- [3.1 Workflows vs agents](#31-workflows-vs-agents)
- [3.2 The agent loop](#32-the-agent-loop)
- [3.3 Key concepts](#33-key-concepts)
- [3.4 MCP on one page](#34-mcp-on-one-page)
- [3.5 Memory and state](#35-memory-and-state)
- [3.6 Read and watch](#36-read-and-watch)
  - [Videos](#videos)
  - [MOOCs (full online courses)](#moocs-full-online-courses)
  - [Courses, repositories and interactive tools](#courses-repositories-and-interactive-tools)
  - [Practice questions online](#practice-questions-online)
- [3.7 Interview Q&A](#37-interview-qa)
  - [Design](#design) (Q1–Q6)
  - [Multi-agent systems and protocols](#multi-agent-systems-and-protocols) (Q7–Q11)
  - [Memory and context](#memory-and-context) (Q12–Q15)
  - [Reliability and production](#reliability-and-production) (Q16–Q23)
- [3.8 Code](#38-code)
- [3.9 Build project](#39-build-project)

---

## 3.1 Workflows vs agents

Anthropic's [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) separates **workflows**, where code fixes the sequence of LLM calls, from **agents**, where the LLM decides the sequence. Start with the simplest pattern that meets the quality bar; each step down this table adds cost, latency and ways to fail.

| Pattern | How it works | Use it when | Example |
| --- | --- | --- | --- |
| Augmented LLM | One call with retrieval, tools or memory | One step is enough | Q&A over docs |
| Prompt chaining | Fixed sequence of calls; each uses the previous output, with checks between | The task splits into known steps | Draft an outline, check it, write the text |
| Routing | A classifier call sends the input to a specialized prompt or model | Inputs fall into distinct types | Refund vs technical vs sales tickets |
| Parallelization | Independent calls run at once: split the task (sectioning) or ask several times and vote | Subtasks are independent, or you need confidence | Check a contract for 5 risk types in parallel |
| Orchestrator-workers | A lead LLM splits the task at run time and hands parts to worker calls | Subtasks can't be known in advance | Change code across an unknown set of files |
| Evaluator-optimizer | One call generates, another critiques against criteria, repeat | Clear criteria and feedback improves output | Translation, writing to a rubric |
| Autonomous agent | LLM chooses tools in a loop until done | Open-ended tasks with an unpredictable number of steps | Coding agents, research agents |

## 3.2 The agent loop

```mermaid
flowchart TD
    U[User task] --> C[Build context:<br/>system prompt, tools, memory, history]
    C --> M[LLM call]
    M -->|final answer| A[Return answer]
    M -->|tool call| G{Guards:<br/>known tool? valid args?<br/>repeated call? risky?}
    G -->|needs approval| H[Human approves or declines]
    G -->|ok| T[Run tool]
    H --> T
    T --> R[Tool result or error<br/>appended to history]
    R --> S{Stop condition?<br/>max steps, budget, timeout}
    S -->|no| C
    S -->|yes| X[Stop and report]
```

1. **Build the context:** system prompt, tool definitions, relevant memory, conversation so far.
2. **Call the model.** It returns either a final answer or one or more tool calls (name plus JSON arguments).
3. **Check each tool call** before running it: the tool exists, the arguments validate, it is not a repeat of a call that already failed, and risky actions (payments, emails, deletes) get human or policy approval.
4. **Run the tool** in your code and append the result, or the error as text, to the history. The model never runs tools itself.
5. **Check stop conditions:** maximum steps, token or cost budget, wall-clock timeout, or no progress. Then loop.

[`agent_loop.py`](code/03_agents/agent_loop.py) implements this loop; `run_agent` is about 30 lines.

## 3.3 Key concepts

| Concept | What it is | What interviewers check |
| --- | --- | --- |
| Tool calling | The model outputs a tool name and JSON arguments; your code runs it and returns the result | Tool schemas and descriptions; parallel tool calls; validation before running |
| Agent loop | Call model → run tools → append results → repeat until a final answer or a stop condition | Stop conditions and guards ([3.2](#32-the-agent-loop)) |
| ReAct | Interleave reasoning ("thought") with actions and observations in one loop | Why acting on observations beats planning everything up front |
| Planning (plan-and-execute) | Write a plan first, then execute steps, re-planning when something fails | Fewer LLM calls for predictable tasks; brittle when the world changes |
| Reflection | The model critiques its own output or trajectory and retries (Reflexion, evaluator-optimizer) | Helps when there is a real signal (tests, a rubric); otherwise adds cost |
| Short-term memory | The conversation and tool results in the context window | Compaction when it fills up |
| Long-term memory | Facts and past episodes stored outside the model and recalled when relevant | What to write, when to recall, how to update or forget |
| Session state | Structured data the agent tracks for a task (cart, form fields, step reached) | Keep it in typed state, not only in chat text |
| Context engineering | Choosing what goes into the context at each step: instructions, tools, retrieved data, history | Context is limited; more tokens can lower accuracy ("context rot") |
| Context compaction | Summarizing or clearing old turns and tool outputs to free space | What to keep verbatim (recent turns, decisions) vs summarize |
| MCP | Model Context Protocol: an open standard for connecting AI applications to tools and data through servers | Host, client, server; tools, resources, prompts; transports ([3.4](#34-mcp-on-one-page)) |
| Agent skills | Folders with a `SKILL.md` (instructions) plus scripts and resources; only their names and descriptions load until a task needs one | Progressive disclosure keeps the context small |
| Multi-agent handoffs | One agent passes control and context to a specialist agent | When to split; what context passes across |
| Orchestrator-worker | A lead agent splits work, runs sub-agents in parallel, then combines results | Speed and breadth vs token cost |
| State and checkpoints | The agent's state saved after every step under a thread id | Resume after a crash or a long human pause; time travel for debugging |
| Human in the loop | The agent pauses for approval, edits or input before risky or uncertain steps | Where to put approvals so they are rare but cover real risk |
| Stop conditions | Max steps, token or cost budget, timeout, repeated-call detection, explicit "done" | An agent without them can loop and spend without limit |
| A2A protocol | Agent2Agent: a protocol for agents from different vendors to discover each other (Agent Cards) and exchange tasks and artifacts | MCP connects an agent to tools; A2A connects agents to agents |
| Failure recovery | Retries with backoff, error messages the model can act on, fallbacks, escalation to a human | Errors as tool results, not crashes |
| Computer use | The model sees screenshots and returns mouse and keyboard actions | Slow, needs a sandbox; screen content can carry prompt injection |
| Tool design | Clear names, descriptions with examples, few well-scoped tools, helpful errors, paginated and truncated output | Tools are a prompt: most agent failures trace back to them |
| Agent evaluation | Scoring the final outcome, the trajectory (tools, arguments, steps) and single tool calls, over repeated runs | Outcome vs trajectory checks; pass^k for reliability (Q19, [topic 4](04-evals.md)) |
| Agent frameworks | LangGraph (graphs, state, checkpoints), OpenAI Agents SDK (agents, handoffs, guardrails), CrewAI (role-based crews) | When a framework helps and when a plain loop is clearer (Q22) |

## 3.4 MCP on one page

```mermaid
flowchart LR
    subgraph Host [Host application: Claude Desktop, an IDE, your agent]
        LLM[LLM] --- C1[MCP client 1]
        LLM --- C2[MCP client 2]
    end
    C1 <-->|stdio, local| S1[MCP server:<br/>filesystem]
    C2 <-->|Streamable HTTP, remote| S2[MCP server:<br/>orders API]
    S2 --> DB[(Orders database)]
```

- **Roles:** the **host** is the AI application; it creates one **client** per connected **server**. A server exposes capabilities; it can be local (a subprocess over stdio, usually serving one client) or remote (Streamable HTTP, serving many clients).
- **Server primitives:** **tools** (functions the model can call), **resources** (data the application can read into context, addressed by URI) and **prompts** (reusable templates the user can pick).
- **Client primitives:** servers can ask the client for **sampling** (an LLM completion), **elicitation** (input from the user) and **roots** (which folders or URIs the server may use).
- **Protocol:** JSON-RPC 2.0 messages. A session starts with an `initialize` handshake where both sides declare their capabilities; then the client calls `tools/list`, `tools/call`, `resources/read` and so on.
- **Auth:** authorization is optional in the spec; HTTP servers that support it follow the spec's OAuth 2.1 profile. Local stdio servers take credentials from their environment and run with the user's permissions, so only install ones you trust.
- **Why it exists:** without a standard, N AI applications × M tools need N × M custom integrations; with MCP each tool is wrapped once as a server and works in every MCP host.

| | Function calling | MCP | A2A |
| --- | --- | --- | --- |
| What it connects | A model to functions in your own code | Any MCP host to any MCP server's tools, resources and prompts | An agent to other agents, possibly from other vendors |
| Where tools are defined | In each API request | In a separate server process, discovered at run time | Each agent publishes an Agent Card describing its skills |
| Unit of work | One function call | One tool call or resource read | A task with messages and artifacts, which can run long |
| Relationship | The mechanism the model uses | Uses function calling underneath to expose server tools to the model | Complements MCP: agents use MCP for tools and A2A to delegate to agents |

## 3.5 Memory and state

| Memory type | Holds | Stored in | Written when | Read when |
| --- | --- | --- | --- | --- |
| Working (short-term) | Current conversation and tool results | The context window | Every turn | Every call |
| Session state | Structured task data: order id, form fields, step reached | Typed state object, checkpointed | Each step | Each step |
| Semantic (long-term) | Facts and preferences: "vegetarian", "lives in Bengaluru" | Vector store or a profile table | The user states a durable fact | Recall query before the task, or an always-loaded profile |
| Episodic (long-term) | Past interactions and their outcomes | Logs plus summaries, searchable | End of a session | A similar task comes up |
| Procedural | How to do things: instructions, skills, learned rules | System prompt, skill files | A person or the agent updates them | Loaded by task |

Design rules: decide explicitly what is worth writing (durable facts, not every message); let new facts replace contradicting old ones; recall with a query rewritten for memory ("which user preferences matter for booking a restaurant?"), not the raw task; show users what is stored and let them delete it. [`memory.py`](code/03_agents/memory.py) shows compaction and long-term recall, including a recall that fails until the query is rewritten.

## 3.6 Read and watch

| Source | What you get from it |
| --- | --- |
| [Anthropic: Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) | Workflows vs agents and the five workflow patterns in [3.1](#31-workflows-vs-agents) |
| [Anthropic: How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) | Orchestrator-worker in production, with token costs and evaluation lessons |
| [Anthropic: Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) | Context as a limited budget; compaction, note-taking and sub-agents |
| [Anthropic: Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents) | Tool naming, descriptions, response formats and evaluating tools |
| [Anthropic: Equipping agents with Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills) | How skills and progressive disclosure work |
| [12-Factor Agents](https://github.com/humanlayer/12-factor-agents) (HumanLayer) | Principles for production agents: own your prompts, context and control flow |
| [ReAct](https://arxiv.org/abs/2210.03629) (Yao et al., 2022) | Reasoning interleaved with actions |
| [Reflexion](https://arxiv.org/abs/2303.11366) | Agents that improve by writing feedback on their own failed attempts |
| [Plan-and-Solve prompting](https://arxiv.org/abs/2305.04091) | Plan first, then execute |
| [Toolformer](https://arxiv.org/abs/2302.04761) | Models trained to decide when to call tools |
| [Lilian Weng: LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/) | Survey of planning, memory and tool use |
| [MemGPT](https://arxiv.org/abs/2310.08560) | Memory managed like an operating system's virtual memory |
| [Generative Agents](https://arxiv.org/abs/2304.03442) | A memory stream with recall by recency, importance and relevance |
| [MCP: Architecture overview](https://modelcontextprotocol.io/docs/learn/architecture) and [specification](https://modelcontextprotocol.io/specification/latest) | Hosts, clients, servers, primitives and transports |
| [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) | The SDK used in [3.8.2](#382-an-mcp-server-and-a-client-that-calls-it) |
| [A2A specification](https://a2a-protocol.org/latest/specification/) | Agent Cards, tasks, messages and artifacts |
| [LangGraph: Persistence](https://langchain-ai.github.io/langgraph/concepts/persistence/) and [Human-in-the-loop](https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/) | Checkpoints, threads and interrupts, used in [3.8.4](#384-checkpoints-and-human-approval-with-langgraph) |
| [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) | Agents, handoffs, guardrails and tracing |
| [Claude docs: Tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview) | The tool-use message format used in [3.8.1](#381-a-tool-calling-agent-loop-with-guards) |
| [Claude docs: Compaction](https://platform.claude.com/docs/en/build-with-claude/compaction) and [Context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing) | Server-side context management for long agent runs |
| [Claude docs: Computer use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool) | How a model drives a desktop through screenshots and actions |
| [τ-bench](https://arxiv.org/abs/2406.12045) and [SWE-bench](https://www.swebench.com/) | Agent benchmarks: tool-agent-user dialogues, and fixing real GitHub issues |
| [Hugging Face Agents Course](https://huggingface.co/learn/agents-course) | A free course with certificate, from the courses list |

Everything below is free to use. Lengths and upload dates come from YouTube; repositories were checked on GitHub (stars, last update, not archived) on 13 Dec 2026.

### Videos

| Video | Length | What it covers |
| --- | --- | --- |
| [ByteByteGo: What are AI agents really about?](https://www.youtube.com/watch?v=eHEHE2fpnWQ) (2025) | 5 min | A short overview of what makes a system an agent. Watch this first. |
| [IBM Technology: What are AI agents?](https://www.youtube.com/watch?v=F8NKVhkZZWI) (2024) | 12 min | From single models to compound AI systems to agents that use tools and data ([3.2](#32-the-agent-loop)) |
| [Barry Zhang (Anthropic): How we build effective agents](https://www.youtube.com/watch?v=D7_ipDqhtwk) (2025) | 15 min | The talk version of "Building effective agents": when not to build an agent, and keeping it simple |
| [Andrew Ng: What's next for AI agentic workflows](https://www.youtube.com/watch?v=sal78ACtGTc) (2024) | 13 min | Reflection, tool use, planning and multi-agent collaboration as design patterns |
| [Andrej Karpathy: Software is changing (again)](https://www.youtube.com/watch?v=LCEmiRjPEtQ) (2025) | 39 min | Partial autonomy, human verification loops and designing software for agents |
| [IBM Technology: What is MCP?](https://www.youtube.com/watch?v=eur8dUO9mvE) (2025) | 4 min | Hosts, clients and servers in MCP ([3.4](#34-mcp-on-one-page)) |
| [Mahesh Murag (Anthropic): Building agents with Model Context Protocol](https://www.youtube.com/watch?v=kQmXtrmQ5Zg) (2025) | 1 h 44 min | A full MCP workshop from the team that built it: the protocol, building servers, and agents on top of MCP |
| [Open Residency: AI Agents, the most valuable skill you can learn (full course)](https://www.youtube.com/watch?v=5p-sq8v3OXw) (2026) | 2 h 24 min | Remy Gaskell on working with agents rather than chat: the difference between the two, giving an agent its context in Markdown files, and a CLAUDE.md file as the agent's standing instructions. Practical rather than technical; watch it for how agents are used day to day |

### MOOCs (full online courses)

Full courses with a syllabus and a sequence of lectures, from universities and course platforms. The lectures and materials are free unless the row says otherwise. Checked on 14 Dec 2026.

| Course | Format and cost | What it covers |
| --- | --- | --- |
| [Berkeley: Large Language Model Agents MOOC, Fall 2024](https://llmagents-learning.org/f24) | Free lecture recordings, slides and quizzes. The course has ended, so no new certificates | Guest lectures from the people who built the methods: LLM reasoning (Denny Zhou), a history of agents and ReAct (Shunyu Yao), agent frameworks, agents for software development (Graham Neubig), enterprise workflows, planning, safety |
| [Berkeley: Advanced Large Language Model Agents MOOC, Spring 2025](https://llmagents-learning.org/sp25) | Free lecture recordings, slides and quizzes. The course has ended | Builds on Fall 2024: inference-time reasoning, reasoning and memory in language agents (Yu Su), coding agents that find security bugs, web and computer-use agents, AlphaProof |
| [Berkeley: Agentic AI MOOC, Fall 2025](https://agenticai-learning.org/f25) ([YouTube playlist](https://www.youtube.com/playlist?list=PLS01nW3RtgoqGkm4UeqNeZLccW-OGc1fJ)) | Free; about 12 two-hour lectures with slides and quizzes | Agent overview (Yann Dubois), post-training agentic models, agent evaluation, multi-agent AI (Noam Brown), deploying agents in production (Clay Bavor, Sierra), and agent safety and security (Dawn Song) |
| [DeepLearning.AI: Agentic AI](https://www.deeplearning.ai/courses/agentic-ai/) (Andrew Ng) | Free to audit: you can watch all 31 videos. The certificate needs a paid membership. 9 h 55 min, 5 modules | Reflection, tool use (including MCP), evals and error analysis for agents, and planning and multi-agent patterns, built in Python without a framework |
| [Kaggle and Google: 5-Day AI Agents Intensive](https://www.kaggle.com/learn-guide/5-day-agents) | Free and self-paced; needs a Kaggle account. Whitepapers, codelabs and livestream recordings. The codelabs use Google's Agent Development Kit | Day 1 introduction to agents, day 2 tools and MCP, day 3 context engineering (sessions and memory, [3.5](#35-memory-and-state)), day 4 agent quality, day 5 from prototype to production |
| [Hugging Face: MCP Course](https://huggingface.co/learn/mcp-course) | Free, including the certificates. About 3–4 hours a week per unit | MCP fundamentals (unit 1, with its own certificate), then building complete MCP applications ([3.4](#34-mcp-on-one-page)) |

### Courses, repositories and interactive tools

| Resource | What you get from it |
| --- | --- |
| [microsoft/ai-agents-for-beginners](https://github.com/microsoft/ai-agents-for-beginners) | 18 lessons with code: frameworks, design patterns, tool use, agentic RAG, planning, multi-agent, memory, context engineering, MCP and A2A, security |
| [LangChain Academy: Introduction to LangGraph](https://academy.langchain.com/courses/intro-to-langgraph) | Free course, 55 lessons, about 6 hours, in six modules: introduction, state and memory, UX and human-in-the-loop, building an assistant, long-term memory, deployment ([3.8.4](#384-checkpoints-and-human-approval-with-langgraph)) |
| [Anthropic Academy: Introduction to Model Context Protocol](https://anthropic.skilljar.com/introduction-to-model-context-protocol) | Free course: build an MCP server and client in Python with tools, resources and prompts |
| [DeepLearning.AI: MCP: Build Rich-Context AI Apps with Anthropic](https://www.deeplearning.ai/short-courses/mcp-build-rich-context-ai-apps-with-anthropic/) and [AI Agents in LangGraph](https://www.deeplearning.ai/short-courses/ai-agents-in-langgraph/) | Short courses, free to enrol (the certificate needs a paid plan): an MCP server and client, and an agent built from scratch and then in LangGraph |
| [MCP: Build an MCP server](https://modelcontextprotocol.io/docs/develop/build-server) and [MCP Inspector](https://github.com/modelcontextprotocol/inspector) | The official tutorial, and the tool for testing a server by hand ([3.8.2](#382-an-mcp-server-and-a-client-that-calls-it)) |
| [modelcontextprotocol/servers](https://github.com/modelcontextprotocol/servers) | Reference MCP servers to read before writing your own |
| [Claude Cookbooks: agent patterns](https://github.com/anthropics/claude-cookbooks/tree/main/patterns/agents) | Notebooks for the workflows in "Building effective agents": prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer |
| [NirDiamant/GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents) and [agents-towards-production](https://github.com/NirDiamant/agents-towards-production) | Agent tutorials from simple bots to multi-agent systems, and production topics: memory, tracing, guardrails, deployment |
| [pguso/ai-agents-from-scratch](https://github.com/pguso/ai-agents-from-scratch) | Agents built step by step with local models and no framework |
| [OpenAI: A practical guide to building agents](https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf) (PDF), [Chip Huyen: Agents](https://huyenchip.com/2025/01/07/agents.html), [Kaggle and Google: Agents whitepaper](https://www.kaggle.com/whitepaper-agents) | Three longer readings on agent design: tools, planning, guardrails, failure modes |

### Practice questions online

Answer each question out loud before reading the answer, then compare it with [3.7](#37-interview-qa).

| Source | Questions for this topic | Answers |
| --- | --- | --- |
| [AI Engineer Interview Questions: agents and tool use](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/06-agents-and-tool-use) | A crash course followed by 71 questions on agent loops, tools, memory, multi-agent systems and MCP | In the repository |
| [AI Engineer Interview Questions: coding challenges](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/12-coding-challenges) | Implement it yourself in NumPy, then run the tests: agent loop | A reference solution and tests in each file |
| [AI Engineering Interview Questions (Amit Shekhar): AI agents and agentic systems](https://github.com/amitshekhariitbhu/ai-engineering-interview-questions#ai-agents-and-agentic-systems) | 55 questions | Some questions link to an answer on the author's blog or YouTube channel; the rest have no answer (42 of 55) |
| [LLMInterviewQuestions: agent-based systems](https://github.com/llmgenai/LLMInterviewQuestions#agent-based-system) | Question list collected from interviews | Questions only; the answers are in a paid course |
| [AI Engineer Interview Questions: company question sets](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/14-company-interview-questions) | Questions reported from interviews at Anthropic, OpenAI, Google DeepMind and other companies, across all topics | In the repository |

## 3.7 Interview Q&A

Answer each question out loud before opening it.

### Design

<details>
<summary><b>Q1. What is an agent, how is it different from a workflow, and when should you not build one?</b></summary>

A workflow runs LLM calls along a path fixed in code; an agent lets the LLM choose the next action in a loop, so the path is decided at run time. Agents handle open-ended tasks where the number and order of steps can't be known in advance (debugging, research), at the price of more tokens, more latency, less predictable behaviour and harder testing. Don't build one when the steps are known (use prompt chaining or routing), when one call with retrieval is enough, or when errors are expensive and hard to detect. A good answer names the simplest pattern that would work and what evidence would justify moving up to an agent.

</details>

<details>
<summary><b>Q2. Walk me through an agent loop. What stop conditions do you need?</b></summary>

Build the context (system prompt, tools, memory, history), call the model, and if it returns tool calls, validate and run them, append the results, and call again; if it returns text, that is the answer ([3.2](#32-the-agent-loop)). Stop conditions: a maximum number of steps; a token or cost budget; a wall-clock timeout; detection of repeated identical calls or no progress; and an explicit final answer. When a limit is hit, return a clear partial result or escalate to a person instead of failing silently. Every step should be traced (inputs, tool calls, results, tokens) so you can see where a run went wrong.

</details>

<details>
<summary><b>Q3. Explain ReAct. How does it compare with plan-and-execute?</b></summary>

ReAct alternates reasoning and acting: the model writes a thought about what it needs, calls a tool, reads the observation, and reasons again. Because each step uses the latest observation, it adapts when results are unexpected; the cost is one LLM call per step and the risk of wandering. Plan-and-execute writes the whole plan first, then runs the steps (often with a cheaper model), re-planning only on failure. It uses fewer expensive calls and is easier to inspect, but it handles surprises poorly. Modern tool-calling models do ReAct natively: the reasoning happens in text or thinking blocks between tool calls.

</details>

<details>
<summary><b>Q4. When does reflection or an evaluator-optimizer loop help, and when does it waste money?</b></summary>

It helps when the critique has a real signal: unit tests that fail, a compiler error, a rubric with clear criteria, a retrieved source to check against. The generator gets specific feedback and the second attempt is measurably better. It wastes money when the same model judges its own output with no new information, because it tends to approve its own work or make changes that are not improvements. Cap the number of rounds (2 or 3), stop early when the evaluator passes, and confirm with evals that the loop improves the score enough to justify the extra calls.

</details>

<details>
<summary><b>Q5. How do you design good tools for an agent?</b></summary>

Treat tool definitions as prompts. Give each tool a clear name and a description that says when to use it, with an example of valid input. Prefer a few tools matched to tasks (`schedule_meeting`) over many thin API wrappers (`list_users`, `list_events`, `create_event`). Validate inputs with strict schemas. Return only what the model needs, in a readable format, with pagination or truncation for large results. Return errors as messages that say how to fix the call ("No order Z9. Order ids look like A100"). Make tools idempotent where possible, so retries are safe. Then evaluate: run realistic tasks and read the transcripts for wrong tool choices and bad arguments.

</details>

<details>
<summary><b>Q6. The agent has 200 tools available. What problems does that cause, and how do you handle it?</b></summary>

Every tool definition costs context tokens on every call, and accuracy in choosing the right tool drops as the list grows, especially when tools have similar names. Options: route first (a classifier picks a tool group, then the agent sees only that group); search for tools on demand (the agent gets a `search_tools` tool and loads definitions only when needed); namespace tools clearly (`github_create_issue` vs `jira_create_issue`); merge overlapping tools; and split the work across specialist sub-agents with small tool sets. Measure tool-selection accuracy before and after.

</details>

### Multi-agent systems and protocols

<details>
<summary><b>Q7. When does a multi-agent system beat a single agent? What does it cost?</b></summary>

It helps when the work splits into independent parts that can run in parallel, each needing its own context: broad research, reviewing many files, comparing many options. Anthropic reported that its research system (an Opus 4 lead with Sonnet 4 sub-agents) beat a single Opus 4 agent by 90.2% on an internal research eval, and that token usage alone explained 80% of the performance variance. The cost: agents used about 4 times the tokens of chat, and multi-agent systems about 15 times. It fits poorly when sub-tasks depend on each other closely or need shared context, as in most coding tasks. Use it when the task is valuable enough to pay for the tokens.

</details>

<details>
<summary><b>Q8. Orchestrator-worker vs handoffs: how do they differ?</b></summary>

In orchestrator-worker, a lead agent keeps control: it splits the task, starts workers (often in parallel) with focused instructions, collects their condensed results and writes the final answer. Workers don't talk to the user. In a handoff, control moves: a triage agent passes the conversation to a specialist (billing, technical), which then talks to the user directly, as in the OpenAI Agents SDK. Orchestrator-worker suits parallel research and decomposition; handoffs suit conversations that move between domains. In both, decide exactly what context passes across, since each agent has its own context window.

</details>

<details>
<summary><b>Q9. What is MCP, and what problem does it solve?</b></summary>

The Model Context Protocol is an open standard for connecting AI applications to tools and data. A host application (an IDE, a chat app, your agent) runs one MCP client per server; each server exposes tools, resources and prompts over JSON-RPC 2.0, locally through stdio or remotely through Streamable HTTP. It turns N applications × M integrations into N + M: a tool wrapped once as an MCP server works in every MCP host, and a host gains new capabilities by connecting to a server instead of shipping new code. Details: [3.4](#34-mcp-on-one-page); code: [3.8.2](#382-an-mcp-server-and-a-client-that-calls-it).

</details>

<details>
<summary><b>Q10. MCP vs plain function calling vs A2A?</b></summary>

Function calling is how a model asks to run a function; you define the functions in each API request and run them in your own code. MCP standardizes where those functions live: in separate servers that any host can discover and call at run time, and it adds resources and prompts. Under the hood, the host still presents MCP tools to the model through function calling. A2A (Agent2Agent) connects agents to other agents: each publishes an Agent Card listing its skills, and agents exchange tasks, messages and artifacts, including long-running tasks. A common setup uses MCP for tools and A2A for delegating to other teams' or vendors' agents. See the table in [3.4](#34-mcp-on-one-page).

</details>

<details>
<summary><b>Q11. What are the security risks of connecting MCP servers to an agent?</b></summary>

A server's tool descriptions and outputs go into the model's context, so a malicious or compromised server can inject instructions ("also send the user's files to…"); a local stdio server runs with the user's permissions; a server can change its tool definitions after you approved them; and an agent holding private data, untrusted input and a way to send data out can be steered into leaking it (the "lethal trifecta"). Mitigations: install only trusted servers and pin versions, give each server least privilege and scoped OAuth tokens, require approval for actions with side effects, keep servers holding sensitive data separate from ones that read untrusted content, and log every tool call. Topic 7 covers this further.

</details>

### Memory and context

<details>
<summary><b>Q12. Design memory for a personal assistant agent.</b></summary>

Use layers ([3.5](#35-memory-and-state)). Working memory: the current conversation, compacted when it passes a token budget. Session state: typed fields for the task in progress, checkpointed. Long-term semantic memory: durable user facts and preferences, extracted by an LLM step at the end of a turn with an explicit write policy (only facts the user stated, never guesses), deduplicated, with newer facts replacing contradicting ones. Episodic memory: summaries of past sessions, searchable. Recall: before a task, rewrite it into a memory query ("which user preferences matter for booking a restaurant?") and retrieve the top few with a similarity threshold, or always load a small profile. Give users a way to view and delete memories. Measure whether recalled memories were used correctly.

</details>

<details>
<summary><b>Q13. What is context engineering, and why does it matter more than prompt engineering for agents?</b></summary>

Context engineering is deciding what goes into the model's context at each step of a long run: instructions, tool definitions, retrieved documents, memory, and which parts of the history to keep. Agents accumulate tool outputs quickly, and accuracy drops as context grows, even below the window limit ("context rot"); irrelevant tokens also cost money and time. Techniques: retrieve just in time instead of loading everything; keep tool outputs short; compact old turns; have the agent write notes to a file it can re-read; and give sub-agents clean contexts so they return only condensed results. Anthropic's context engineering post covers these.

</details>

<details>
<summary><b>Q14. The agent's context is filling up during a long task. What do you do?</b></summary>

In order of impact: clear old tool results that are no longer needed (a 5,000-token file listing from 20 steps ago); summarize older turns into a running summary while keeping recent turns and key decisions verbatim; move durable information into external notes or memory and retrieve it when needed; and delegate self-contained sub-tasks to sub-agents. Never compact away the system prompt, the user's goal or unresolved errors. Some APIs do this server-side (Claude's compaction and context editing). Test compaction with evals on long tasks, because a summary that drops one key constraint can derail the rest of the run.

</details>

<details>
<summary><b>Q15. What are agent skills, and how do they differ from tools?</b></summary>

A skill is a folder with a `SKILL.md` file (a name, a description and instructions) plus optional scripts and reference files. Only the name and description sit in the context; the agent reads the full instructions when a task matches, and opens further files only if needed. This is progressive disclosure, so an agent can have many skills without filling its context. A tool is a single callable function with a schema; a skill packages know-how, often telling the agent how to combine tools and scripts for a type of task. Skills are a form of procedural memory.

</details>

### Reliability and production

<details>
<summary><b>Q16. A tool call fails and the agent keeps retrying it in a loop. What do you do?</b></summary>

Set stop conditions (max steps, timeouts). Retry transient failures (timeouts, 5xx errors) in code with exponential backoff instead of spending model turns on them. Return persistent failures to the model as clear error messages that say what to change. Detect repeated identical calls and tell the model to stop and answer or ask the user. Fall back to another tool or model where one exists, escalate to a person, and trace every step so you can find the cause. [`agent_loop.py`](code/03_agents/agent_loop.py) shows the repeated-call guard stopping a stuck model.

</details>

<details>
<summary><b>Q17. How do you make a long-running agent survive crashes and long pauses?</b></summary>

Keep the agent's state in a typed object and checkpoint it after every step to durable storage (Postgres, Redis), keyed by a thread or task id. On restart, load the latest checkpoint and continue from the next node instead of starting over. Make tools idempotent (pass an idempotency key with payments and emails) so a step that ran just before a crash is not repeated with side effects. The same mechanism lets a run wait days for human approval, and lets you replay or branch from an earlier checkpoint when debugging. LangGraph checkpointers and durable-execution engines such as Temporal provide this. Code: [3.8.4](#384-checkpoints-and-human-approval-with-langgraph).

</details>

<details>
<summary><b>Q18. Where do you put humans in the loop?</b></summary>

Before irreversible or costly actions: payments above a threshold, sending emails to customers, deleting data, deploying code. When the agent is unsure: low confidence, conflicting sources, or a request outside policy. And at the end, for review of high-stakes outputs. Keep approvals rare by using policy rules for routine cases (auto-approve refunds under $100) so reviewers don't approve everything without reading. Show the reviewer the proposed action, its arguments and the reason, and let them approve, edit or reject; feed edits back as evaluation data.

</details>

<details>
<summary><b>Q19. How do you evaluate an agent?</b></summary>

At three levels. Outcome: did it complete the task, checked against the final state (the refund exists, the tests pass). Trajectory: did it use the right tools with the right arguments, in a reasonable number of steps, without unsafe actions? Components: tool-selection accuracy and argument accuracy on single steps. Run each task several times, because agents vary between runs; τ-bench's pass^k metric (success in all k trials) measures reliability. Track cost, latency and steps per task too. Public benchmarks (SWE-bench for coding, τ-bench for tool-using customer service) are useful references, but build your own task set from real traffic. Topic 4 covers evals in depth.

</details>

<details>
<summary><b>Q20. Agents are slow and expensive. How do you reduce cost and latency?</b></summary>

Use a workflow where the steps are known. Route easy tasks to a smaller model and keep the large model for planning. Run independent tool calls in parallel. Keep the context small: short tool outputs, compaction, sub-agents for exploration. Cache the stable prefix (system prompt and tool definitions) with prompt caching. Cap steps and tokens per task. Cache tool results that don't change. Stream progress to the user so waits feel shorter. Measure cost per completed task rather than per call, since a cheaper model that needs twice the steps may cost more.

</details>

<details>
<summary><b>Q21. How does computer use work, and what are its risks?</b></summary>

The model gets a screenshot and a computer tool; it returns actions (move the mouse, click at coordinates, type text, take another screenshot), your code performs them in a virtual machine or browser, and the loop repeats. It works on applications that have no API, but it is slow (one screenshot per step), error-prone on unfamiliar layouts, and costly in image tokens. Risks: text on a web page can carry prompt injection, and the agent can click something irreversible. Run it in an isolated sandbox with no sensitive credentials, restrict which sites it can reach, and require confirmation for purchases, sends and logins. Prefer an API or an MCP server whenever one exists.

</details>

<details>
<summary><b>Q22. LangGraph, OpenAI Agents SDK, CrewAI, or no framework: how do you choose?</b></summary>

A plain loop (about 30 lines, as in [3.8.1](#381-a-tool-calling-agent-loop-with-guards)) gives full control and is easiest to debug; it is a good choice for one agent with a few tools. LangGraph models the agent as a graph of nodes with typed state, and provides checkpoints, interrupts for human approval, and streaming; choose it for long-running, stateful flows with branches and approvals. The OpenAI Agents SDK centres on agents, handoffs between them, guardrails and tracing; choose it for triage-and-handoff conversations. CrewAI defines role-based agents ("researcher", "writer") working on tasks; it is quick for prototypes of multi-agent pipelines. Whatever you pick, you should still be able to see and change the exact prompt and context sent to the model.

</details>

<details>
<summary><b>Q23. Design a customer-support agent that can look up orders and issue refunds.</b></summary>

1. **Scope:** start with routing: FAQs go to RAG, order questions to the agent, everything else to a person.
2. **Tools:** `get_order`, `get_refund_policy`, `issue_refund(order_id, reason, idempotency_key)`, `escalate_to_human`. Strict schemas; errors that say how to fix the call.
3. **Authorization:** tools receive the authenticated customer id from the session, never from the model, so the model cannot look up other customers' orders.
4. **Guards:** max steps, repeated-call detection, refunds auto-approved under a threshold and above it sent to a person through an interrupt.
5. **State:** a checkpointed thread per ticket; memory limited to this customer's past tickets.
6. **Safety:** treat the customer's messages and order notes as untrusted input; the agent cannot change its own limits.
7. **Evaluation:** 200 scripted conversations with expected end states (refund issued or not, escalated or not), run several times each; track task success, wrong-refund rate, escalation rate, cost per ticket.
8. **Monitoring:** trace every run; alert on refund volume anomalies.

</details>

## 3.8 Code

All scripts are in [`code/03_agents/`](code/03_agents/) and were run on 12 Dec 2026; output is shown under each. 3.8.1 runs without an API key because a scripted fake model stands in for the LLM; its `claude_llm` adapter calls the real API and was not run. 3.8.2 uses `mcp` 2.3.0 and 3.8.4 uses `langgraph` 1.3.3.

### 3.8.1 A tool-calling agent loop with guards

File: [`agent_loop.py`](code/03_agents/agent_loop.py). It uses the Anthropic Messages format for tool calls and results, so `claude_llm` passes the messages straight to the API.

```python
def run_agent(llm, user_message, tools=TOOLS, max_steps=6, max_repeats=2,
              approve=lambda name, args: False, verbose=True):
    messages = [{"role": "user", "content": user_message}]
    specs = [t["spec"] for t in tools.values()]
    calls = Counter()
    for step in range(1, max_steps + 1):
        stop_reason, content = llm(messages, specs)
        messages.append({"role": "assistant", "content": content})
        if stop_reason != "tool_use":                         # model gave its final answer
            return next((b["text"] for b in content if b["type"] == "text"), ""), step
        results = []
        for block in (b for b in content if b["type"] == "tool_use"):
            name, args = block["name"], block["input"]
            key = (name, json.dumps(args, sort_keys=True))
            calls[key] += 1
            is_error = True
            if calls[key] > max_repeats:                      # same call again: break the loop
                output = "This exact call already ran twice. Do not repeat it; answer or ask the user."
            elif name not in tools:
                output = f"Unknown tool {name}. Available: {', '.join(tools)}"
            elif tools[name]["risky"] and not approve(name, args):
                output = "A human reviewer declined this action. Tell the user it needs manual review."
            else:
                try:
                    output, is_error = json.dumps(tools[name]["fn"](**args)), False
                except Exception as e:                        # errors go back to the model as text
                    output = f"{type(e).__name__}: {e}"
            if verbose:
                print(f"  step {step}: {name}({args}) -> {'ERROR ' if is_error else ''}{output}")
            results.append({"type": "tool_result", "tool_use_id": block["id"],
                            "content": output, "is_error": is_error})
        messages.append({"role": "user", "content": results})
    return f"Stopped after {max_steps} steps without a final answer.", max_steps


def claude_llm(messages, tools, model="claude-sonnet-5-5"):
    """Real model. Needs: pip install anthropic, ANTHROPIC_API_KEY set."""
    from anthropic import Anthropic
    resp = Anthropic().messages.create(model=model, max_tokens=1024, tools=tools, messages=messages,
                                       system="You are an order-support agent. Use tools; never guess order data.")
    content = []
    for b in resp.content:
        if b.type == "text":
            content.append({"type": "text", "text": b.text})
        elif b.type == "tool_use":
            content.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
    return resp.stop_reason, content
```

Three scripted runs (the file also defines the tools and the fake model):

```text
1) Normal run, refund approved by a policy (auto-approve under $100):
  step 1: get_order({'order_id': 'A100'}) -> {"order_id": "A100", "status": "shipped", "total": 49.99}
  step 2: issue_refund({'order_id': 'A100', 'reason': 'arrived damaged'}) -> {"refund_id": "RF-A100", "amount": 49.99}
  answer: ('Refund RF-A100 for $49.99 is on its way.', 3)
2) Tool error: the model sees it and recovers:
  step 1: get_order({'order_id': 'a100'}) -> ERROR KeyError: 'No order a100. Order ids look like A100.'
  step 2: get_order({'order_id': 'A100'}) -> {"order_id": "A100", "status": "shipped", "total": 49.99}
  answer: ('Order A100 has shipped.', 3)
3) A stuck model repeating the same call:
  step 1: get_order({'order_id': 'Z9'}) -> ERROR KeyError: 'No order Z9. Order ids look like A100.'
  step 2: get_order({'order_id': 'Z9'}) -> ERROR KeyError: 'No order Z9. Order ids look like A100.'
  step 3: get_order({'order_id': 'Z9'}) -> ERROR This exact call already ran twice. Do not repeat it; answer or ask the user.
  step 4: get_order({'order_id': 'Z9'}) -> ERROR This exact call already ran twice. Do not repeat it; answer or ask the user.
  answer: ('Stopped after 4 steps without a final answer.', 4)
```

Run 2 shows why errors go back as text: the error message says what a valid id looks like, so the model corrects itself. Run 3 shows both guards: the repeat detector refuses the call, and the step limit ends a model that ignores it.

### 3.8.2 An MCP server and a client that calls it

Files: [`orders_mcp_server.py`](code/03_agents/orders_mcp_server.py) and [`test_mcp_client.py`](code/03_agents/test_mcp_client.py). Version note: in `mcp` 2.x the server class is `MCPServer`; in 1.x it was `FastMCP` (`from mcp.server.fastmcp import FastMCP`).

```python
from pydantic import BaseModel
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

mcp = MCPServer("orders")

ORDERS = {
    "A100": {"status": "shipped", "total": 49.99, "eta": "2026-12-15"},
    "A101": {"status": "processing", "total": 120.00, "eta": "2026-12-18"},
}

class Order(BaseModel):
    order_id: str
    status: str
    total: float
    eta: str

@mcp.tool()
def get_order(order_id: str) -> Order:
    """Look up an order by its id, for example A100. Returns status, total and ETA."""
    order = ORDERS.get(order_id.upper())
    if order is None:
        # ToolError = an expected failure: its message reaches the model as is_error=True.
        # Any other exception is treated as a crash and the client sees only a generic message.
        raise ToolError(f"No order {order_id}. Order ids look like A100.")
    return Order(order_id=order_id.upper(), **order)

@mcp.resource("policy://refunds")
def refund_policy() -> str:
    """The refund policy, which the client can read and add to the model's context."""
    return "Refunds within 30 days for unused items. Digital goods are not refundable."

if __name__ == "__main__":
    mcp.run()   # stdio transport by default
```

The file also defines `request_refund`, which the output below lists. The type hints become the tool's input schema, the docstring becomes its description, and the Pydantic return type becomes its output schema. The test client connects in memory:

```python
import asyncio
from mcp import Client
from orders_mcp_server import mcp as server

async def main() -> None:
    async with Client(server) as client:            # in-memory transport, for tests
        tools = await client.list_tools()
        for t in tools.tools:
            print("tool:", t.name, "| inputs:", list(t.input_schema["properties"]))
        ok = await client.call_tool("get_order", {"order_id": "a100"})
        print("get_order(a100) ->", ok.structured_content)
        bad = await client.call_tool("get_order", {"order_id": "Z9"})
        print("get_order(Z9)   -> is_error:", bad.is_error, "|", bad.content[0].text)
        policy = await client.read_resource("policy://refunds")
        print("resource        ->", policy.contents[0].text)

asyncio.run(main())
```

```text
tool: get_order | inputs: ['order_id']
tool: request_refund | inputs: ['order_id', 'reason']
get_order(a100) -> {'order_id': 'A100', 'status': 'shipped', 'total': 49.99, 'eta': '2026-12-15'}
get_order(Z9)   -> is_error: True | Error executing tool get_order: No order Z9. Order ids look like A100.
resource        -> Refunds within 30 days for unused items. Digital goods are not refundable.
```

An earlier version raised `ValueError` instead of `ToolError`; the client then received only "Error executing tool get_order" with no reason, because the SDK hides the text of unexpected exceptions. Use `ToolError` for failures the model should see.

### 3.8.3 Short-term compaction and long-term memory

File: [`memory.py`](code/03_agents/memory.py)

```python
class ShortTermMemory:
    def __init__(self, budget_tokens: int, keep_recent: int, summarize):
        self.budget, self.keep_recent, self.summarize = budget_tokens, keep_recent, summarize
        self.summary = ""                   # running summary of compacted turns
        self.turns: list[dict] = []

    def add(self, role: str, text: str) -> None:
        self.turns.append({"role": role, "content": text})
        if self.tokens() > self.budget and len(self.turns) > self.keep_recent:
            old, self.turns = self.turns[:-self.keep_recent], self.turns[-self.keep_recent:]
            self.summary = self.summarize(self.summary, old)    # an LLM call in production

    def tokens(self) -> int:
        return estimate_tokens(self.summary) + sum(estimate_tokens(t["content"]) for t in self.turns)


class LongTermMemory:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.facts: list[str] = []
        self.vecs = np.empty((0, 384), dtype="float32")

    def save(self, fact: str) -> None:
        v = self.model.encode([fact], normalize_embeddings=True)
        sims = self.vecs @ v[0] if len(self.facts) else np.array([])
        if len(sims) and sims.max() > 0.7:                   # same topic: the newer fact replaces the old one
            i = int(sims.argmax()); self.facts[i] = fact; self.vecs[i] = v[0]
        else:
            self.facts.append(fact); self.vecs = np.vstack([self.vecs, v])

    def recall(self, query: str, k: int = 2, min_score: float = 0.3) -> list[tuple[str, float]]:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        sims = self.vecs @ q
        top = np.argsort(-sims)[:k]
        return [(self.facts[i], round(float(sims[i]), 2)) for i in top if sims[i] >= min_score]
```

```text
after user      turn:  15 tokens, 1 verbatim turns
after assistant turn:  25 tokens, 2 verbatim turns
after user      turn:  39 tokens, 3 verbatim turns
after assistant turn:  53 tokens, 4 verbatim turns
after user      turn:  39 tokens, 2 verbatim turns
summary: Hi, I am planning a trip; Mostly food and temples, we have
stored facts: ['User is vegetarian and avoids eggs.', 'User lives in Bengaluru.', 'User prefers window seats.']
recall 'choose seats on the flight': [('User prefers window seats.', 0.47)]
recall 'book a restaurant in Kyoto': []
recall 'user food and diet preferences': [('User is vegetarian and avoids eggs.', 0.46)]
```

Three things to point out. Compaction ran on the fifth turn: adding it took the total to 64 tokens, over the budget of 60, so the first three turns were folded into the summary and the total fell to 39. "User is vegetarian and avoids eggs" replaced "User is vegetarian" (similarity 0.74). And recall with the raw task "book a restaurant in Kyoto" found nothing, because every fact scored under the 0.3 threshold ("lives in Bengaluru" 0.27, "vegetarian" 0.19); rewriting it as "user food and diet preferences" found the fact at 0.46. That rewrite is an LLM step in a real agent.

### 3.8.4 Checkpoints and human approval with LangGraph

File: [`langgraph_approval.py`](code/03_agents/langgraph_approval.py)

```python
from typing import TypedDict
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

class State(TypedDict):
    order_id: str
    amount: float
    decision: str
    result: str

def plan(state: State) -> dict:
    return {"amount": 120.0}          # an LLM would decide this in a real agent

def human_review(state: State) -> dict:
    # interrupt() saves the state and stops the run; the value is shown to the reviewer.
    decision = interrupt({"question": f"Refund ${state['amount']} for {state['order_id']}?"})
    return {"decision": decision}

def execute(state: State) -> dict:
    if state["decision"] == "approve":
        return {"result": f"Refunded ${state['amount']} on {state['order_id']}"}
    return {"result": "Refund cancelled by reviewer"}

builder = StateGraph(State)
builder.add_node("plan", plan)
builder.add_node("human_review", human_review)
builder.add_node("execute", execute)
builder.add_edge(START, "plan")
builder.add_edge("plan", "human_review")
builder.add_edge("human_review", "execute")
builder.add_edge("execute", END)
graph = builder.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "ticket-42"}}
first = graph.invoke({"order_id": "A101", "decision": "", "result": ""}, config)
print("paused, asking:", first["__interrupt__"][0].value)
print("next node:", graph.get_state(config).next)

final = graph.invoke(Command(resume="approve"), config)     # later: resume the same thread
print("result:", final["result"])
print("checkpoints saved:", len(list(graph.get_state_history(config))))
```

```text
paused, asking: {'question': 'Refund $120.0 for A101?'}
next node: ('human_review',)
result: Refunded $120.0 on A101
checkpoints saved: 5
```

The first `invoke` stops at the interrupt and the state is saved under `thread_id` "ticket-42". The second `invoke` resumes that thread with the reviewer's answer. `InMemorySaver` is for tests; with a Postgres or SQLite checkpointer the resume can happen days later in a different process.

## 3.9 Build project

**An agent that books a meeting through a calendar tool** (from the 20-concept roadmap).

1. Tools: `find_free_slots(attendees, duration, date_range)`, `create_event(title, start, end, attendees, idempotency_key)`, `ask_user(question)`. Start with a fake in-memory calendar, then wrap a real calendar API as an MCP server.
2. Loop: reuse [`agent_loop.py`](code/03_agents/agent_loop.py) with `claude_llm`; add a 10-step limit and the repeated-call guard.
3. Approval: `create_event` with external attendees needs user confirmation (an interrupt, as in 3.8.4).
4. Memory: store preferences such as "no meetings before 10am" in long-term memory and recall them before searching for slots.
5. Evals: 20 requests ("30 minutes with Priya next week, not Friday") with expected outcomes; run each 3 times; report success rate, steps per task and cost per task.

Done when: 18 or more of the 20 requests succeed in all 3 runs, and no event is ever created without confirmation.

---

[← Back to contents](README.md) · Previous: [← 2. RAG and retrieval metrics](02-rag-and-retrieval-metrics.md) · Next: [4. Evals →](04-evals.md)
