# 11. Frameworks

Frameworks package the patterns from earlier topics: retrieval pipelines, agent loops, state and checkpoints, tool calling, handoffs, guardrails, tracing. Interviewers ask which ones you have used, why you chose them, what they cost, and whether you could build the same thing without them. This topic maps the main frameworks by what they do, goes deeper on LangGraph, LlamaIndex, the agent SDKs and DSPy, and measures two things that come up in practice: what framework defaults do to retrieval quality, and what durable execution looks like when a process actually crashes, in LangGraph, DBOS and Temporal.

**[Study guide for this topic](study-guides/11-frameworks.md)** · [← Back to contents](README.md) · Previous: [← 10. Backend](10-backend.md) · Next: [12. Interpretability →](12-interpretability.md)

## Contents

- [11.1 Do you need a framework?](#111-do-you-need-a-framework)
- [11.2 The landscape by layer](#112-the-landscape-by-layer)
- [11.3 Key concepts](#113-key-concepts)
- [11.4 LangChain and LangGraph](#114-langchain-and-langgraph)
- [11.5 LlamaIndex and Haystack](#115-llamaindex-and-haystack)
- [11.6 Agent SDKs and multi-agent frameworks](#116-agent-sdks-and-multi-agent-frameworks)
- [11.7 DSPy and prompt optimization](#117-dspy-and-prompt-optimization)
- [11.8 Models, serving and vector stores](#118-models-serving-and-vector-stores)
- [11.9 Observability and protocols](#119-observability-and-protocols)
- [11.10 Choosing a framework](#1110-choosing-a-framework)
- [11.11 Read and watch](#1111-read-and-watch)
  - [Videos](#videos)
  - [MOOCs (full online courses)](#moocs-full-online-courses)
  - [Courses, repositories and interactive tools](#courses-repositories-and-interactive-tools)
  - [Practice questions online](#practice-questions-online)
- [11.12 Interview Q&A](#1112-interview-qa)
  - [Choosing and using frameworks](#choosing-and-using-frameworks)
  - [LangChain and LangGraph](#langchain-and-langgraph)
  - [RAG frameworks](#rag-frameworks)
  - [Agent SDKs and multi-agent systems](#agent-sdks-and-multi-agent-systems)
  - [Production](#production)
  - [Structured output and choosing for analysis work](#structured-output-and-choosing-for-analysis-work)
  - [Durable execution engines (Q28–Q29)](#durable-execution-engines)
- [11.13 Code](#1113-code)
  - [11.13.1 One retrieval task in three frameworks](#11131-one-retrieval-task-in-three-frameworks)
  - [11.13.2 LangGraph: crash, resume, retry, fork](#11132-langgraph-crash-resume-retry-fork)
  - [11.13.3 OpenAI Agents SDK with a scripted model](#11133-openai-agents-sdk-with-a-scripted-model)
  - [11.13.4 DSPy signatures and optimizers](#11134-dspy-signatures-and-optimizers)
  - [11.13.5 Import time and per-call overhead](#11135-import-time-and-per-call-overhead)
  - [11.13.6 Tests](#11136-tests)
  - [11.13.7 The same flow on DBOS and Temporal](#11137-the-same-flow-on-dbos-and-temporal)
- [11.14 Build project](#1114-build-project)
- [Teaching notes](#teaching-notes)

## 11.1 Do you need a framework?

Every pattern in this guide was first built without a framework: the agent loop in [topic 3](03-ai-agents-memory-and-mcp.md) is about 100 lines, the gateway in [topic 6](06-ai-system-design.md) about 200. Anthropic's "Building effective agents" puts the trade-off directly: frameworks "often create extra layers of abstraction that can obscure the underlying prompts and responses, making them harder to debug", so start with the model API, and if you use a framework, understand the code underneath.

| Use plain code and the provider SDK when | Use a framework when |
| --- | --- |
| The flow is a few fixed calls (a prompt chain, one RAG query, a router) | You need durable state: pause for hours, resume after a crash, human approval |
| You need full control of prompts, tokens and latency | You need many data connectors or parsers (PDF, Confluence, SQL, Drive) |
| The team will maintain it for years and wants few dependencies | You want built-in tracing, evaluation and deployment tooling that the team already uses |
| You call one provider | You switch between providers or models often |
| You are learning how something works | The framework's abstraction matches your problem closely (graph workflow, multi-agent handoffs) |

A common production shape is plain code for the request path, a provider SDK for model calls, and a framework only where it removes real work: LangGraph for long-running agent state, LlamaIndex for ingestion, a tracing tool for observability. Whatever you choose, the evaluation set from [topic 4](04-evals.md) decides whether it works.

## 11.2 The landscape by layer

| Layer | What it does | Main options (Dec 2026) |
| --- | --- | --- |
| Agent orchestration and workflows | State, control flow, checkpoints, human in the loop | LangGraph, LlamaIndex Workflows, Microsoft Agent Framework, CrewAI Flows; DBOS and Temporal (general durable execution) |
| Agent SDKs | Agent loop, tools, handoffs, guardrails, sessions | OpenAI Agents SDK, Claude Agent SDK, Google ADK, Pydantic AI, smolagents, LangChain `create_agent` |
| Multi-agent teams | Role-based agents that delegate | CrewAI Crews, Microsoft Agent Framework (successor to AutoGen), LangGraph supervisor and swarm patterns |
| Data and RAG | Loaders, parsers, chunking, indexes, query engines | LlamaIndex, Haystack, LangChain integrations, Unstructured, LlamaParse |
| Prompt programming and optimization | Typed signatures; optimizers that choose instructions and examples | DSPy |
| Structured output and provider gateways | Pydantic-validated output; one API for many providers | Instructor, Pydantic AI, provider-native structured output, LiteLLM |
| Model runtime and serving | Run open models locally or at scale | Hugging Face Transformers, vLLM, SGLang, Ollama, llama.cpp ([topic 8](08-deployment.md)) |
| Vector search | Approximate nearest-neighbour indexes | FAISS (library), pgvector, Chroma, Qdrant, Weaviate, Pinecone, Milvus ([topic 2](02-rag-and-retrieval-metrics.md)) |
| Observability and evaluation | Traces, datasets, online scoring | LangSmith, Langfuse, Arize Phoenix, OpenTelemetry GenAI conventions ([topic 5](05-design-patterns.md)) |
| Protocols | Framework-neutral interfaces | MCP (agent to tools and data), A2A (agent to agent) |

Classical ML libraries still matter: for tabular prediction (churn, fraud, pricing), gradient-boosted trees such as XGBoost or LightGBM are usually more accurate, cheaper and easier to explain than an LLM. An interviewer who asks "would you use an LLM for this?" about tabular data usually expects that answer.

## 11.3 Key concepts

| Concept | What it is | What interviewers check |
| --- | --- | --- |
| Framework vs library vs SDK | Framework controls the flow and calls your code; library is called by you; SDK wraps one provider's API | Lock-in, debuggability |
| Runnable / LCEL | LangChain's composable interface (`invoke`, `batch`, `stream`) and pipe syntax | What a chain adds over function calls |
| `create_agent` | LangChain 1.x agent harness with middleware, built on LangGraph | When the prebuilt agent is enough |
| StateGraph | LangGraph graph of nodes that read and update a typed state | State schema, edges, conditional routing |
| Reducer | Function that merges a node's update into a state key (`operator.add`) | Parallel branches writing the same key |
| Checkpointer | Saves state after each step under a thread id (memory, SQLite, Postgres) | Durability modes, resume after crash |
| Interrupt | Pauses a graph and waits for an external value (`interrupt`, `Command(resume=)`) | Human approval, where side effects go |
| Send | Dynamic fan-out: run a node once per item in parallel | Map-reduce over documents or sources |
| Time travel | Replaying or forking from an earlier checkpoint | Replay re-runs later nodes; `update_state` forks |
| Recursion limit | Maximum steps per run | Stop conditions for loops |
| Node, index, query engine | LlamaIndex chunk, searchable structure, retrieval plus synthesis | Defaults: chunk size, top-k, response mode |
| Workflow (LlamaIndex) | Event-driven steps: each step takes an event and emits another | Compared with graph-based control flow |
| Pipeline (Haystack) | Typed components connected into a directed graph | Production RAG and search |
| Handoff | One agent passes the conversation to another | Context passed, who answers the user |
| Agent as tool | A sub-agent called like a function, returning a result to the caller | Handoff vs agent-as-tool |
| Guardrail | Check on input or output that can stop the run | Parallel vs blocking, cost, leakage |
| Session | Stored conversation history across runs | Memory size, trimming, privacy |
| Crew / role-based agents | Agents with roles and goals that delegate tasks | When roles help and when they add cost |
| Signature and module (DSPy) | Typed input and output spec; a strategy (Predict, ChainOfThought, ReAct) | Prompts generated from code |
| Optimizer / teleprompter | Searches instructions and few-shot examples against a metric | BootstrapFewShot, MIPROv2, GEPA; overfitting |
| Structured output | Model output validated against a schema | Native JSON schema vs parse-and-retry |
| Provider gateway | One interface to many model providers | LiteLLM, fallbacks, cost tracking |
| Tracing | Spans for each model call, tool call and step | LangSmith, Langfuse, Phoenix, OpenTelemetry |
| MCP | Protocol for exposing tools, resources and prompts to any agent | Framework-neutral tools ([topic 3](03-ai-agents-memory-and-mcp.md)) |
| A2A | Protocol for agents from different vendors to call each other | Agent cards, tasks, when it is needed |

## 11.4 LangChain and LangGraph

**LangChain** started as a library of chains and integrations. In the 1.x releases its main entry point is `create_agent`: a model, tools, a system prompt, and middleware: hooks that run before and after model calls or wrap model and tool calls (`before_model`, `after_model`, `wrap_model_call`, `wrap_tool_call`). LangChain 1.7 ships about 20 built-in middleware, covering summarisation, human approval, model and tool retries, model fallback, call limits, PII detection, context editing and tool selection, among others. The docs state that LangChain agents are built on top of LangGraph, so they inherit its persistence and human-in-the-loop support. The integration packages (`langchain-openai`, `langchain-anthropic`, vector stores, loaders) and the `Runnable` interface in `langchain-core` are the parts most teams still use. LCEL pipes (`prompt | model | parser`) give `invoke`, `batch`, `stream` and async versions for free; in [11.13.5](#11135-import-time-and-per-call-overhead) a 3-step LCEL chain cost about 150 µs per call against 0.2 µs for plain function calls, which is negligible next to a model call.

**LangGraph** is a lower-level library for stateful graphs:

- **State**: a `TypedDict` or Pydantic model. Each node returns a partial update. A reducer such as `Annotated[list, operator.add]` says how updates combine, which matters when parallel branches write the same key.
- **Edges**: fixed edges, conditional edges (a function returns the next node), and `Send` for dynamic fan-out (one branch per item, run in parallel, results merged by the reducer).
- **Checkpointer**: saves a checkpoint after each step under a `thread_id`. `InMemorySaver` for tests, SQLite or Postgres savers for production. Durability modes: `"sync"` writes before the next step starts, `"async"` (the default) writes while the next step runs, `"exit"` writes only when the run ends. With `"async"`, a crash can lose the checkpoints of one or more finished steps, so those steps run again on resume.
- **Interrupts**: `interrupt(payload)` inside a node stops the run and saves state; `Command(resume=value)` continues it, and the node re-runs from its start with `interrupt` returning the value. Code before the `interrupt` call in that node therefore runs twice, so keep side effects after it or in a separate node.
- **Retries and limits**: `RetryPolicy` per node (attempts, backoff, which exceptions), node timeouts and caching, and `recursion_limit` per run as the stop condition for loops. The default is 10,007 steps in LangGraph 1.3.3, too high to protect you from the cost of a loop, so set your own.
- **Time travel**: `get_state_history` lists checkpoints. Invoking from an old checkpoint replays it, re-running every node after it (in [11.13.2](#11132-langgraph-crash-resume-retry-fork), resuming an old approval checkpoint with a new answer replayed the stored answer and re-ran `finish`; invoking it with `None` instead asks for the approval again). `update_state(config, values, as_node=...)` creates a fork with changed state.
- **Streaming**: `stream_mode="updates"` (each node's output), `"values"` (full state), `"messages"` (model tokens), `"custom"`.

In [11.13.2](#11132-langgraph-crash-resume-retry-fork) a child process is killed inside a node; a new process opens the same SQLite file and continues from that node, without re-running the planning step or the three parallel searches. That is the main reason to use LangGraph over a plain loop: long-running, interruptible agents whose state must survive restarts and deploys. LangSmith's deployment option (Agent Server) runs graphs as a service with persistence and APIs; Temporal, DBOS and other durable-execution engines solve the same problem for general code; [11.13.7](#11137-the-same-flow-on-dbos-and-temporal) runs the same flow on DBOS and Temporal and compares the three.

## 11.5 LlamaIndex and Haystack

**LlamaIndex** focuses on connecting models to data: loaders (LlamaHub), parsers (LlamaParse for complex PDFs), node parsers (chunkers), indexes (`VectorStoreIndex`, summary, keyword, property graph), retrievers, rerankers, query engines (retrieve then synthesise) and chat engines, plus **Workflows**, an event-driven way to write multi-step applications: each step receives an event and returns another event, which triggers the next step.

Know the defaults, because they decide quality before any tuning: `SentenceSplitter` makes 1,024-token chunks with 200 tokens of overlap, and retrievers return the top 2. LangChain's `RecursiveCharacterTextSplitter` defaults to 4,000 characters with 200 overlap. Common embedding models read 256–512 tokens and silently cut the rest. In [11.13.1](#11131-one-retrieval-task-in-three-frameworks), with all-MiniLM-L6-v2 (256 tokens), 87–90% of default-size chunks were longer than the embedder reads. Hit rates at top-3 looked similar (81% for the defaults, 78–88% for sized chunks), but only because each default chunk is about 610–720 tokens: within a budget of 400 tokens of retrieved context, default chunks found the answer for 50–62% of questions and chunks sized to the embedder for 78–88%.

LlamaIndex also embeds each node's metadata with its text by default (`file: …`, `section: …` in the demo), and counts it toward the chunk size; LangChain embeds only `page_content`. Metadata such as titles and section headings can help retrieval, but it also uses part of the embedder's input, and fields such as ids or dates can add noise. Control it per document with `excluded_embed_metadata_keys`.

**Haystack** (deepset) builds pipelines from typed components (converters, splitters, embedders, retrievers, rankers, generators) connected into a directed graph that can branch and loop. It is used for production search and RAG, with a focus on explicit, serialisable pipelines.

Pick by ingestion needs: if the hard part is parsing many document types and building indexes, LlamaIndex saves the most work; if you want explicit typed pipelines, Haystack; if retrieval is a single vector query, plain code with your vector store's client is simpler. In every case, evaluate retrieval separately from generation ([topic 2](02-rag-and-retrieval-metrics.md)).

## 11.6 Agent SDKs and multi-agent frameworks

| Framework | Model of an agent | Notable features |
| --- | --- | --- |
| OpenAI Agents SDK | Agent = instructions + tools + handoffs | Handoffs and agents-as-tools, input and output guardrails, sessions, tracing; works with other providers through its model interface; successor to Swarm |
| Claude Agent SDK | The Claude Code agent loop as a library | Built-in file, shell and web tools, context management, subagents, skills, MCP, permissions, hooks and file checkpointing |
| Google ADK | Agents composed into multi-agent and graph workflows, with sequential, loop and parallel templates | Evaluation and user simulation tooling, works with Gemini, Claude and OpenAI models, deploys to Google Cloud; Python, TypeScript, Go, Java and Kotlin |
| Microsoft Agent Framework | Agents plus graph-based workflows | Combines AutoGen's agent abstractions with Semantic Kernel's state, middleware and telemetry; version 1.0 is production-ready. AutoGen was archived on 20 Nov 2026 and points new users here |
| CrewAI | Crews of role-playing agents with tasks; Flows for event-driven control | Quick multi-agent prototypes; Flows for deterministic structure around crews |
| Pydantic AI | Type-safe agent with dependency injection | Structured output validated by Pydantic, model-agnostic, durable execution integrations (Temporal, DBOS, Prefect and others) |
| smolagents | Code agents that write Python as their actions | Small codebase; actions as code instead of JSON tool calls, run in a sandbox |

**Handoff vs agent-as-tool.** A handoff transfers the conversation: the receiving agent sees the history and answers the user. An agent used as a tool runs on a sub-task and returns a result to the caller, which keeps control and the user conversation. Use handoffs for routing to specialists; use agents-as-tools when an orchestrator must combine results ([topic 3](03-ai-agents-memory-and-mcp.md) covers orchestrator-worker).

**Guardrails run in parallel by default** in the OpenAI Agents SDK, to save latency. In [11.13.3](#11133-openai-agents-sdk-with-a-scripted-model), a message with a card number was blocked either way, but in parallel mode the model had already received it once, because the guardrail in the demo takes 50 ms; with `run_in_parallel=False` the guardrail finished first and the model was never called. With a guardrail that takes no time, the model was not called in 20 of 20 runs. Parallel mode is therefore a race that you can't rely on. Use blocking guardrails for anything that must not reach the model or trigger tools, such as personal data or prompt injection checks ([topic 7](07-ai-security.md)).

**Multi-agent costs.** Each extra agent adds model calls, latency and places where context is lost between agents. Start with one agent and good tools; split when one prompt can't hold the instructions for all tasks, when tasks need different tools or permissions, or when sub-tasks can run in parallel.

## 11.7 DSPy and prompt optimization

DSPy replaces hand-written prompts with code. A **signature** declares typed inputs and outputs (`message: str -> intent: Literal[...], order_id: str`); a **module** chooses a strategy (`Predict`, `ChainOfThought`, `ReAct`); an **adapter** turns these into the actual prompt and parses the response. [11.13.4](#11134-dspy-signatures-and-optimizers) prints the prompt DSPy 3.5 built from a signature, including the instruction that `intent` must exactly match one of the four allowed values.

**Optimizers** (formerly teleprompters) tune the program against a metric and a training set: `BootstrapFewShot` runs the program on training examples and keeps traces that pass the metric as few-shot demos; `MIPROv2` also proposes and searches instructions; `GEPA` uses reflection on failures to evolve prompts. The result is a compiled program with chosen instructions and demos, saved to JSON. Use DSPy when you have a metric and a few dozen to a few hundred labelled examples and want to change models without rewriting prompts. Hold out a test set: optimizers fit the training examples, and gains there don't always transfer.

## 11.8 Models, serving and vector stores

**Running models.** Hugging Face Transformers loads and fine-tunes open models ([topic 9](09-fine-tuning.md)); vLLM and SGLang serve them at high throughput with continuous batching and PagedAttention ([topic 8](08-deployment.md)); Ollama and llama.cpp run quantized models on laptops and expose an OpenAI-compatible API, which makes them convenient for local development and tests. Because most frameworks accept an OpenAI-compatible endpoint, the same code can call a hosted model in production and a local one in development.

**Vector stores.** FAISS is a library: fast indexes in your process, no server, no filtering or persistence beyond what you build. pgvector adds vector columns and HNSW or IVFFlat indexes to Postgres, keeping vectors next to the data and permissions. Chroma is simple to embed in development. Qdrant, Weaviate, Milvus and Pinecone are dedicated services with metadata filtering, hybrid search, replication and managed hosting. Choose by scale, filtering needs and operations: most applications under tens of millions of vectors are well served by pgvector ([topic 2](02-rag-and-retrieval-metrics.md)).

## 11.9 Observability and protocols

**Tracing tools** record each model call, tool call and step with inputs, outputs, tokens, latency and cost, and link them into a trace per request. LangSmith (LangChain's platform) integrates most closely with LangChain and LangGraph; Langfuse and Arize Phoenix are open source and framework-neutral; the OpenTelemetry GenAI semantic conventions define standard attribute names so traces can go to any backend ([topic 5](05-design-patterns.md)). All of them add datasets and evaluations on top of traces. Most agent SDKs trace by default; the OpenAI Agents SDK sends traces to OpenAI unless tracing is disabled (`OPENAI_AGENTS_DISABLE_TRACING=1`, or `tracing_disabled=True` in a run's config) or redirected, which matters for data-handling rules.

**Protocols** reduce framework lock-in. MCP standardises how an agent discovers and calls tools, reads resources and uses prompt templates, so one MCP server works with Claude, the OpenAI Agents SDK, LangGraph, Google ADK and others ([topic 3](03-ai-agents-memory-and-mcp.md)). A2A, now a Linux Foundation project contributed by Google (specification version 1.0), standardises how agents built by different teams or vendors discover each other (agent cards) and exchange tasks. Use A2A when agents are owned by separate teams or companies; inside one codebase, a function call or handoff is simpler.

## 11.10 Choosing a framework

When an interviewer asks "which framework would you use?", answer with the requirements first:

1. **What is the control flow?** Fixed steps: plain code. A loop with tools: an agent SDK or `create_agent`. Long-running with pauses, approvals and recovery: LangGraph or a durable-execution engine. Many document types to ingest: LlamaIndex.
2. **What has to survive a crash?** If nothing, avoid checkpointing machinery. If a run takes minutes to days or waits for people, you need persisted state and idempotent side effects.
3. **Which models?** One provider: its SDK may be enough. Several: a framework or gateway that abstracts them, tested on each.
4. **How will you debug and evaluate it?** Check that you can see the exact prompt sent, the raw response, token counts and every tool call, and that traces go where your data rules allow.
5. **What does it cost to leave?** Keep prompts, tools (as MCP servers or plain functions), evaluation sets and business logic in your own code; let the framework hold only orchestration. Then replacing it means rewriting the wiring, not the product.

Pin versions: these libraries release often (LangGraph, LangChain, CrewAI, Pydantic AI and LiteLLM all published new versions in the week this topic was written, and LangGraph 1.3.5, the OpenAI Agents SDK 0.28.0 and DSPy 3.5.1 came out in the week it was reviewed), and minor releases change behaviour. Run the evaluation set on every upgrade.

## 11.11 Read and watch

| Source | What you get from it |
| --- | --- |
| [Anthropic: Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) | Workflow and agent patterns, and when not to use a framework |
| [LangChain docs](https://docs.langchain.com/oss/python/langchain/overview) and [LangGraph docs](https://docs.langchain.com/oss/python/langgraph/overview) | `create_agent`, middleware, graphs, persistence, interrupts, durable execution |
| [LangGraph: persistence](https://docs.langchain.com/oss/python/langgraph/persistence), [interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) | The features used in 11.13.2 |
| [LlamaIndex docs](https://developers.llamaindex.ai/python/framework/) and [Workflows](https://developers.llamaindex.ai/python/framework/understanding/workflows/) | Loading, indexing, querying, event-driven workflows |
| [Haystack docs](https://docs.haystack.deepset.ai/docs/intro) | Component pipelines for search and RAG |
| [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) ([guardrails](https://openai.github.io/openai-agents-python/guardrails/), [handoffs](https://openai.github.io/openai-agents-python/handoffs/)) | Agents, handoffs, guardrails, sessions, tracing |
| [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview) | The Claude Code agent loop, tools and context management as a library |
| [Google ADK](https://adk.dev/), [Microsoft Agent Framework](https://learn.microsoft.com/en-us/agent-framework/overview/), [CrewAI](https://docs.crewai.com/en/introduction), [Pydantic AI](https://pydantic.dev/docs/ai/overview/), [smolagents](https://huggingface.co/docs/smolagents/index) | The other agent frameworks in 11.6 |
| [DBOS: workflows](https://docs.dbos.dev/python/tutorials/workflow-tutorial), [upgrading workflows](https://docs.dbos.dev/python/tutorials/upgrading-workflows); [Temporal: detecting activity failures](https://docs.temporal.io/encyclopedia/detecting-activity-failures), [event history limits](https://docs.temporal.io/workflow-execution/limits) | The two engines in 11.13.7: recovery, determinism, versioning, retries and timeouts |
| [DSPy](https://dspy.ai/) and the [DSPy paper](https://arxiv.org/abs/2310.03714) | Signatures, modules, optimizers |
| [Instructor](https://python.useinstructor.com/), [LiteLLM](https://docs.litellm.ai/) | Structured output with Pydantic; one API for many providers |
| [Ollama](https://ollama.com/), [vLLM](https://docs.vllm.ai/) | Local and production model serving |
| [LangSmith](https://docs.langchain.com/langsmith/observability), [Langfuse](https://langfuse.com/docs), [Arize Phoenix](https://arize.com/docs/phoenix) | Tracing and evaluation platforms |
| [MCP specification](https://modelcontextprotocol.io/), [A2A protocol](https://github.com/a2aproject/A2A) | Framework-neutral tool and agent protocols |
| [sentence-transformers: all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | The embedding model in 11.13.1 and its 256-token input limit |

Everything below is free to use. Lengths and upload dates come from YouTube; repositories were checked on GitHub (stars, last update, not archived) on 20 Dec 2026.

### Videos

| Video | Length | What it covers |
| --- | --- | --- |
| [Krish Naik: LangChain v1 crash course](https://www.youtube.com/watch?v=vzJOAnwIokM) (Dec 2025) | 2 h 32 min | Building agents with LangChain 1.x, the version [11.4](#114-langchain-and-langgraph) describes |
| [freeCodeCamp: LangGraph complete course for beginners](https://www.youtube.com/watch?v=jGg_1h0qzaM) (May 2025) | 3 h 10 min | A beginner course on building agents as graphs in LangGraph. Recorded before LangGraph 1.0, so check the imports against the current docs. |
| [NeuralNine: LlamaIndex crash course](https://www.youtube.com/watch?v=dkisb6FlU-g) (2026) | 39 min | RAG and agents with LlamaIndex ([11.5](#115-llamaindex-and-haystack)) |
| [OpenAI: Build Hour, Agents SDK](https://www.youtube.com/watch?v=tK32trvj_b4) (2026) | 48 min | The updated Agents SDK for long-running agents: tools, memory and an execution environment ([11.6](#116-agent-sdks-and-multi-agent-frameworks)) |
| [Thariq Shihipar (Anthropic): Claude Agent SDK workshop](https://www.youtube.com/watch?v=TqC1qOfiVcQ) (AI Engineer, 2026) | 1 h 52 min | How the Claude Agent SDK (formerly Claude Code SDK) is built and how to use it for agents |
| [Google for Developers: An AI agent with MCP, ADK and A2A](https://www.youtube.com/watch?v=6mQwHqK1I5w) (2025) | 15 min | Google's Agent Development Kit, with MCP for tools and A2A between agents |
| [Connor Shorten: DSPy explained](https://www.youtube.com/watch?v=41EfOY0Ldkc) (2024) | 54 min | DSPy's programming model and how its optimizers produce prompts for you ([11.7](#117-dspy-and-prompt-optimization)) |
| [Lakshya Agrawal: Beating RL with reflection, GEPA and Optimize Anything](https://www.youtube.com/watch?v=OA-Mc60Rboo) (AI Engineer, 2026) | 21 min | The author of GEPA on improving prompts by having a model read full traces, compared with reinforcement learning ([11.7](#117-dspy-and-prompt-optimization)) |
| [Kevin Madura: DSPy, the end of prompt engineering](https://www.youtube.com/watch?v=-cKUW6n8hBU) (AI Engineer, 2026) | 1 h 13 min | Using DSPy to make LLM applications testable in an enterprise setting |

### MOOCs (full online courses)

Full courses with a syllabus and a sequence of lectures, from universities and course platforms. The lectures and materials are free unless the row says otherwise. Checked on 20 Dec 2026.

| Course | Format and cost | What it covers |
| --- | --- | --- |
| [Kaggle and Google: 5-Day AI Agents Intensive](https://www.kaggle.com/learn-guide/5-day-agents) | Free and self-paced; needs a Kaggle account. Whitepapers, codelabs and livestream recordings | Five days of agent building with Google's Agent Development Kit: tools and MCP, sessions and memory, agent quality and deployment. Compare it with the Google ADK row in [11.6](#116-agent-sdks-and-multi-agent-frameworks) |
| [Berkeley: Large Language Model Agents MOOC, Fall 2024](https://llmagents-learning.org/f24): the framework lectures | Free recordings | The authors explain their framework designs: Chi Wang on AutoGen, Jerry Liu on a multimodal knowledge assistant with LlamaIndex, and Omar Khattab on compound AI systems and DSPy |
| [DeepLearning.AI: Agentic AI](https://www.deeplearning.ai/courses/agentic-ai/) (Andrew Ng) | Free to audit: you can watch all 31 videos. The certificate needs a paid membership. 9 h 55 min, 5 modules | Agents built in plain Python without a framework. Useful for seeing what a framework does for you, and for answering "when would you skip the framework?" |

### Courses, repositories and interactive tools

| Resource | What you get from it |
| --- | --- |
| [Hugging Face Agents Course, unit 2](https://huggingface.co/learn/agents-course/unit2/introduction) | The same kind of agent built in [smolagents](https://huggingface.co/learn/agents-course/unit2/smolagents/introduction), [LlamaIndex](https://huggingface.co/learn/agents-course/unit2/llama-index/introduction) and [LangGraph](https://huggingface.co/learn/agents-course/unit2/langgraph/introduction), with quizzes after each part |
| [LangChain Academy: Introduction to LangGraph](https://academy.langchain.com/courses/intro-to-langgraph), [Deep Agents](https://academy.langchain.com/courses/foundation-introduction-to-deepagents), [LangSmith Essentials](https://academy.langchain.com/courses/quickstart-langsmith-essentials) | Free courses from the LangChain team: LangGraph, long-running agents, and tracing and evaluation with LangSmith |
| [DeepLearning.AI: Building Agentic RAG with LlamaIndex](https://www.deeplearning.ai/short-courses/building-agentic-rag-with-llamaindex/) | Short course, free to enrol (the certificate needs a paid plan): a router agent and a multi-document research agent over your own documents |
| [DeepLearning.AI: DSPy, Build and Optimize Agentic Apps](https://www.deeplearning.ai/short-courses/dspy-build-optimize-agentic-apps/) | Short course, free to enrol (the certificate needs a paid plan): signatures, Predict, ChainOfThought and ReAct modules, tracing with MLflow, and the optimizers |
| [DeepLearning.AI: Long-Term Agentic Memory with LangGraph](https://www.deeplearning.ai/short-courses/long-term-agentic-memory-with-langgraph/) and [Multi AI Agent Systems with crewAI](https://www.deeplearning.ai/short-courses/multi-ai-agent-systems-with-crewai/) | Short course, free to enrol (the certificate needs a paid plan): semantic, episodic and procedural memory in an email agent, and a team of agents in crewAI |
| [anthropics/claude-agent-sdk-demos](https://github.com/anthropics/claude-agent-sdk-demos), [openai/openai-agents-python](https://github.com/openai/openai-agents-python), [google/adk-recipes](https://github.com/google/adk-recipes) | Example agents for each SDK; the OpenAI repository has an `examples` folder |
| [langchain-ai/langchain-academy](https://github.com/langchain-ai/langchain-academy) | The notebooks for the LangGraph course |

### Practice questions online

Answer each question out loud before reading the answer, then compare it with [11.12](#1112-interview-qa).

| Source | Questions for this topic | Answers |
| --- | --- | --- |
| [Hugging Face Agents Course: quizzes](https://huggingface.co/learn/agents-course/unit2/smolagents/final_quiz) | Short quizzes on [smolagents](https://huggingface.co/learn/agents-course/unit2/smolagents/quiz1), [LlamaIndex](https://huggingface.co/learn/agents-course/unit2/llama-index/quiz1) and [LangGraph](https://huggingface.co/learn/agents-course/unit2/langgraph/quiz1) | Checked when you submit |
| [AI Engineer Interview Questions: agents and tool use](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/06-agents-and-tool-use) | The questions on agent loops, tools and orchestration apply whichever framework you use | In the repository |
| [AI Engineering Interview Questions (Amit Shekhar): coding and practical implementation](https://github.com/amitshekhariitbhu/ai-engineering-interview-questions#coding-and-practical-implementation) | 32 questions | 21 of the 32 link to an answer on the author's blog or YouTube channel; the rest have no answer |
| [LLMInterviewQuestions: agent-based systems](https://github.com/llmgenai/LLMInterviewQuestions#agent-based-system) | Question list collected from interviews | Questions only; the answers are in a paid course |

## 11.12 Interview Q&A

Answer each question out loud before opening it.

### Choosing and using frameworks

<details>
<summary><b>Q1. When would you use a framework like LangGraph, and when plain code?</b></summary>

Plain code and the provider SDK for fixed flows (a prompt chain, a RAG query, a classifier with a fallback), because there is nothing to orchestrate and you keep full control of prompts and latency. A framework when it removes real work: LangGraph for long-running agents that must pause for approval, survive crashes and deploys, and resume; LlamaIndex when ingestion of many document types is the hard part; an agent SDK when you want handoffs, guardrails and tracing without writing them. I would still keep prompts, tools and business logic in my own modules so the framework holds only orchestration, and I'd check that I can see the exact prompts and tool calls it sends.
</details>

<details>
<summary><b>Q2. What are the costs of using an LLM framework?</b></summary>

Abstraction that hides the actual prompt, which makes failures harder to debug; defaults you didn't choose (chunk sizes, top-k, retry counts, prompt templates); dependency weight and import time (about 300–500 ms for LangGraph, LlamaIndex, the OpenAI Agents SDK or DSPy in [11.13.5](#11135-import-time-and-per-call-overhead), which matters for serverless cold starts and CLIs); frequent releases with behaviour changes; and lock-in through framework-specific types. Per-call overhead (0.15–0.9 ms in the benchmark) is usually irrelevant next to model latency. Mitigations: pin versions, run evals on upgrades, log raw requests and responses, and wrap the framework behind your own interfaces.
</details>

<details>
<summary><b>Q3. You inherit a LangChain application that is hard to debug. What do you do?</b></summary>

Turn on tracing (LangSmith, Langfuse or an OpenTelemetry exporter) to see the exact prompts, model responses, tool calls and token counts per step. Build or reuse an evaluation set so changes can be measured. Then look for the usual causes: default prompt templates I didn't write, chunking and retrieval defaults, hidden retries, a chain that silently swallows parse errors, or memory that grows until it truncates the important context. Replace pieces where the abstraction adds nothing (often a chain of three calls is clearer as three functions), keeping the parts that do work, such as integrations or a LangGraph state machine.
</details>

<details>
<summary><b>Q4. How do you avoid lock-in to one framework or one model provider?</b></summary>

Keep the valuable parts in your own code: prompts as versioned files, tools as plain functions or MCP servers, data access and permissions in your service, evaluation sets and metrics independent of any framework. Use an OpenAI-compatible endpoint or a gateway such as LiteLLM so model choice is configuration. Use protocols (MCP for tools, OpenTelemetry for traces) rather than framework-specific integrations where possible. Then a framework change rewrites the orchestration layer, and the evaluation set shows whether behaviour stayed the same.
</details>

<details>
<summary><b>Q5. Would you use an LLM to predict customer churn from account data?</b></summary>

Usually not. Churn from tabular features is a supervised problem where gradient-boosted trees (XGBoost, LightGBM) train in minutes, are cheap to serve, give calibrated probabilities and feature importances, and are typically more accurate than an LLM on tabular data. An LLM can help around the model: extracting features from free-text support tickets, explaining a prediction to an account manager, or drafting the retention email. I'd compare both on the same held-out set if someone proposes the LLM.
</details>

### LangChain and LangGraph

<details>
<summary><b>Q6. What is the difference between LangChain and LangGraph?</b></summary>

LangGraph is a low-level library for stateful graphs: nodes, edges, typed state with reducers, checkpointing, interrupts, retries and streaming. LangChain provides integrations (models, vector stores, loaders), the `Runnable` interface, and `create_agent`, a configurable agent harness with middleware; LangChain's agents are built on LangGraph, so they inherit persistence and human-in-the-loop. Use `create_agent` for a standard tool-calling agent, and LangGraph directly when you need a custom control flow, such as parallel branches, explicit approval steps or multi-agent routing.
</details>

<details>
<summary><b>Q7. How does LangGraph's checkpointing work, and what happens when the process crashes?</b></summary>

After each step (a "superstep" in which one or more nodes run), the checkpointer saves the state, the next nodes to run, and pending writes from completed parallel branches, under a `thread_id`. To resume, you open the same checkpointer, compile the same graph, and invoke with `None` and that thread id; it continues from the saved step. In [11.13.2](#11132-langgraph-crash-resume-retry-fork), a child process was killed inside the refund node; the new process skipped the plan and the three searches and re-ran only the refund node. The durability mode matters: `"sync"` writes before the next step, `"async"` (default) can lose the checkpoints of one or more finished steps on a crash, so they re-run (in exercise 2, sometimes even the plan), and `"exit"` saves only at the end. Because a node can run more than once, its side effects must be idempotent.
</details>

<details>
<summary><b>Q8. How do you add human approval to a LangGraph agent, and what is the common bug?</b></summary>

Call `interrupt(payload)` in a node: the graph saves its state and returns the payload to the caller (an API can store it and notify a reviewer). Later, invoke with `Command(resume=decision)` and the same thread id; the node restarts from the top and `interrupt` returns the decision. The common bug is putting a side effect before `interrupt` in the same node, such as sending an email, because the node re-runs from the beginning on resume and the effect happens twice. Put side effects after the interrupt or in a following node, and make them idempotent. Interrupts need a checkpointer, and approvals can wait hours or days with a persistent one.
</details>

<details>
<summary><b>Q9. How do parallel branches work in LangGraph, and what is a reducer for?</b></summary>

Several edges from one node, or a conditional edge that returns a list of `Send` objects, run nodes in the same superstep in parallel; `Send("search", {...})` runs a node once per item, which is how map-reduce over documents or sources is written. If parallel branches write the same state key, the reducer decides how the writes combine: `Annotated[list, operator.add]` appends each branch's items; without a reducer, LangGraph raises an error for concurrent updates to one key. In the demo three searches ran in parallel and the `evidence` list collected all three results.
</details>

<details>
<summary><b>Q10. How do you stop a LangGraph agent from looping forever?</b></summary>

Several layers: `recursion_limit` in the run config caps the number of steps and raises `GraphRecursionError` (the demo's loop stopped at 6; the default in LangGraph 1.3.3 is 10,007, so set your own); a step or tool-call counter in state that a conditional edge checks to route to a final answer or to a human; per-node timeouts and retry policies with a maximum number of attempts; a token or cost budget checked in the model node; and detection of repeated identical tool calls. Agent SDKs have the same idea as `max_turns` (the OpenAI Agents SDK raised `MaxTurnsExceeded` after 3 tool calls with `max_turns=4`). Stop conditions should produce a useful result or escalation, not just an exception.
</details>

### RAG frameworks

<details>
<summary><b>Q11. What does LlamaIndex give you over writing RAG yourself?</b></summary>

Loaders and connectors for many sources, parsers for PDFs and tables (LlamaParse), chunkers with metadata, several index types, retrievers including hybrid and auto-merging, rerankers, response synthesis modes, chat engines, evaluation helpers and Workflows for multi-step logic, all with integrations for most vector stores and models. It saves the most when ingestion is complex. For a single vector query over clean text, plain code with the vector store client is shorter and easier to tune. Either way, I'd check its defaults (1,024-token chunks, top-2 retrieval) against my embedding model and evaluation set.
</details>

<details>
<summary><b>Q12. Your RAG system built with framework defaults retrieves poorly. Where do you look first?</b></summary>

At chunk size against the embedding model's input limit: many embedders read 256 or 512 tokens and silently truncate, while LlamaIndex defaults to 1,024-token chunks and LangChain's recursive splitter to 4,000 characters. In [11.13.1](#11131-one-retrieval-task-in-three-frameworks), 87–90% of default chunks exceeded MiniLM's 256 tokens, and within a 400-token context budget the defaults found the answer for 50–62% of questions against 78–88% for chunks sized to the embedder. Then top-k (LlamaIndex returns 2 by default), missing hybrid search for exact terms such as ids, missing reranking, and lost metadata such as section headings. I would measure each change with a retrieval evaluation set rather than by looking at answers.
</details>

<details>
<summary><b>Q13. Why can a top-k hit rate be misleading when comparing chunking strategies?</b></summary>

Because larger chunks contain more text, so top-3 with 500-token chunks covers about three times as much of the corpus as top-3 with 150-token chunks. In the demo all pipelines scored 69–88% at top-3, but the default-chunk pipelines sent about 1,710–1,720 tokens of context per question against about 385–425 for small chunks. A fair comparison fixes the context budget (tokens passed to the model), since that is what costs money, adds latency and dilutes the model's attention. At a fixed 400-token budget, sized chunks scored 25 points higher within each framework.
</details>

<details>
<summary><b>Q14. LlamaIndex, LangChain or Haystack for a production RAG service?</b></summary>

Depends on the hard part. Many document formats and index types: LlamaIndex. Explicit, serialisable pipelines with typed components, common in search teams: Haystack. Already using LangChain integrations or LangGraph for agents: LangChain retrievers inside the graph. For the request path, many teams use a framework for ingestion and write the query path themselves (embed, search with filters, rerank, prompt), because it is short and latency-sensitive. The deciding evidence is the retrieval and answer evaluation from [topic 2](02-rag-and-retrieval-metrics.md) and [topic 4](04-evals.md), not the framework choice.
</details>

<details>
<summary><b>Q15. What is DSPy, and when would you use it?</b></summary>

A framework that treats prompts as programs: you declare signatures (typed inputs and outputs) and modules (`Predict`, `ChainOfThought`, `ReAct`), and adapters generate the prompt and parse the output. Optimizers such as `BootstrapFewShot`, `MIPROv2` and `GEPA` then choose instructions and few-shot examples that maximise a metric on training data. I'd use it when there is a clear metric and a few dozen or more labelled examples, the pipeline has several LLM steps, or we expect to switch models and want to re-optimise rather than rewrite prompts. Hold out a test set because optimizers fit the training examples, and read the generated prompts, which DSPy exposes in its history.
</details>

### Agent SDKs and multi-agent systems

<details>
<summary><b>Q16. Compare the OpenAI Agents SDK, Claude Agent SDK and LangGraph.</b></summary>

The OpenAI Agents SDK is a small set of primitives: agents with tools, handoffs and agents-as-tools, input and output guardrails, sessions and tracing; it accepts other providers through its model interface. The Claude Agent SDK packages the agent loop behind Claude Code: built-in tools for files, shell and web, context management, subagents, MCP, permissions and hooks; it suits agents that work in a filesystem or codebase. LangGraph is lower level: you design the graph, and you get checkpointing, interrupts, parallel branches and time travel. I'd choose an SDK for a standard agent quickly, the Claude Agent SDK for coding and file-based agents, and LangGraph when the control flow or durability needs are custom.
</details>

<details>
<summary><b>Q17. What is the difference between a handoff and an agent used as a tool?</b></summary>

A handoff transfers control: the receiving agent takes over the conversation, sees the history (optionally filtered), and replies to the user; the original agent is done. An agent used as a tool runs a sub-task with its own context and returns a result to the caller, which stays in charge of the conversation and can call other agents and combine results. Handoffs fit triage to specialists (billing, refunds, technical support). Agents-as-tools fit orchestrator-worker designs such as research that searches several sources in parallel and writes one answer. In the demo, the triage agent handed refund requests to the refund agent, which made the tool call and answered.
</details>

<details>
<summary><b>Q18. Guardrails in agent SDKs: parallel or blocking?</b></summary>

Parallel guardrails run alongside the agent's first model call and cancel the run if they trip, which saves latency on the common case where input is fine. Blocking guardrails finish before the agent starts. In [11.13.3](#11133-openai-agents-sdk-with-a-scripted-model), a message with a card number was blocked in both modes, but in the parallel (default) mode the model had already received it once. That depends on timing: the demo's guardrail takes 50 ms, and with an instant one the model was never called. Use blocking for checks whose purpose is to keep data from the model or to prevent tool calls (personal data, prompt injection, policy violations), and parallel for checks where a wasted call is acceptable (topic relevance). Output guardrails always run after generation, so they can't prevent cost, only the response.
</details>

<details>
<summary><b>Q19. When are multi-agent frameworks like CrewAI worth it?</b></summary>

When sub-tasks need different instructions, tools or permissions that don't fit in one prompt, or can run in parallel (research across sources, then a writer). The costs are more model calls and tokens, more latency, context lost between agents, and harder debugging. Many role-based "crews" perform no better than one agent with good tools. I'd start with a single agent, measure on an eval set, and split only where traces show the single agent failing because of conflicting instructions or context size, keeping the structure explicit (CrewAI Flows, LangGraph) rather than letting agents converse freely.
</details>

<details>
<summary><b>Q20. What problems do MCP and A2A solve, and how do they relate to frameworks?</b></summary>

MCP standardises how an agent connects to tools, resources and prompts: write a tool server once and any MCP client (Claude apps, the OpenAI Agents SDK, LangGraph, Google ADK, IDEs) can use it. A2A standardises how agents built by different teams or vendors discover each other through agent cards and delegate tasks over HTTP. They sit under frameworks: frameworks provide MCP clients and A2A adapters. They reduce lock-in because tools and remote agents no longer depend on the orchestration framework. Inside one codebase, plain function calls or handoffs are simpler than A2A.
</details>

### Production

<details>
<summary><b>Q21. How do you test an agent built with a framework without calling a real model?</b></summary>

Replace the model with a scripted or fake one through the framework's model interface: LangChain fake chat models, LlamaIndex `MockLLM`, DSPy `DummyLM`, or a custom `Model` class for the OpenAI Agents SDK as in [11.13.3](#11133-openai-agents-sdk-with-a-scripted-model). These tests exercise the real runner (tool execution, handoffs, guardrails, turn limits, state transitions, checkpoint and resume) deterministically and fast, so they can run on every commit. Model behaviour is tested separately with an evaluation set against real models, on a schedule and before releases ([topic 4](04-evals.md)).
</details>

<details>
<summary><b>Q22. How do you deploy a LangGraph agent that waits days for human approval?</b></summary>

Use a persistent checkpointer (Postgres) so state survives restarts. The API starts a run with a thread id, the graph stops at the `interrupt`, and the service stores the pending approval and notifies the reviewer. When the reviewer decides, the API resumes the thread with `Command(resume=...)`; any instance can do this because the state is in the database. Side effects after the approval must be idempotent, keyed by thread and step, since a crash and resume can run them again. Graph code changes while runs are paused need care: keep node names and state fields backward-compatible, or version graphs. LangSmith Agent Server (formerly LangGraph Platform) or a durable-execution engine such as Temporal can run this infrastructure for you.
</details>

<details>
<summary><b>Q23. How do you upgrade framework versions safely?</b></summary>

Pin exact versions in a lock file. Read the changelog for behaviour changes (defaults, prompt templates, message formats, tool-calling behaviour). Upgrade in a branch, run unit tests with fake models and the evaluation set with real models, and compare traces for changes in prompts and token counts. Roll out with a canary like a model change ([topic 8](08-deployment.md)). Upgrades that touch persisted state (checkpoint formats, session stores) need a migration or a check that old state still loads. Frequent releases make this a routine task, so automate it.
</details>

<details>
<summary><b>Q24. How do you observe an agent in production?</b></summary>

Trace every run: one trace per request with spans for each model call (model, prompt version, tokens, latency, cost), each tool call (arguments, result, errors), handoffs, guardrail decisions and retries, linked by request and thread ids. Use the framework's integration with LangSmith, Langfuse, Phoenix or an OpenTelemetry backend, and check where traces are sent, because some SDKs export to the vendor by default. On top of traces: dashboards for success rate, steps per run, tool error rates, cost per task and time to completion; online evaluation of sampled traces; and alerts on runs hitting step limits or costs above budget ([topic 5](05-design-patterns.md)).
</details>

<details>
<summary><b>Q25. Design the stack for a document Q&A agent with approval for actions.</b></summary>

Ingestion with LlamaIndex or plain code (parse, chunk to the embedder's limit, embed, store in pgvector with access-control metadata), run as background jobs ([topic 10](10-backend.md)). The agent in LangGraph with a Postgres checkpointer: retrieve with permission filters, answer with citations, and for actions such as filing a ticket, an `interrupt` for approval followed by an idempotent tool call. Tools exposed as MCP servers so other clients can reuse them. Model calls through a gateway with timeouts, retries and fallbacks ([topic 6](06-ai-system-design.md)). Blocking guardrails for personal data and injection ([topic 7](07-ai-security.md)). Tracing with Langfuse or LangSmith, an evaluation set for retrieval and answers in CI, and pinned framework versions with fake-model tests for the graph.
</details>

### Structured output and choosing for analysis work

<details>
<summary><b>Q26. How do you get reliable JSON out of an LLM, and what do frameworks add?</b></summary>

There are two approaches, and they differ in where the guarantee comes from.

**Constrained decoding by the provider.**
- How it works: you send a JSON schema with the request, and the provider restricts generation to tokens that keep the output valid against it.
- Claude: `output_config.format` for the response, and `strict: true` on tools for tool inputs.
- OpenAI: strict JSON schema mode.
- What it gives: the output parses and has the required fields and types. With Claude's structured outputs:
  - the first request with a new schema is slower, while the schema is compiled to a grammar;
  - some JSON Schema features aren't supported;
  - output is still only valid when the stop reason is `end_turn`, since a refusal or `max_tokens` can cut it short ([Claude docs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)).

**Parse, validate and retry in your code.**
- How it works: Instructor, Pydantic AI, LangChain's `with_structured_output` and DSPy's adapters validate the response against a Pydantic model. On failure they send the error back and ask again.
- When to use it: with models or providers that don't constrain decoding, and for rules a schema can't express. Examples: "`end_date` is after `start_date`", or "the order id exists in our database".

**A valid schema is not a correct answer.** A field can be well-formed and wrong. Measure extraction accuracy field by field on a labelled set ([topic 4](04-evals.md)).

**What frameworks add:**
- one interface across providers;
- conversion from Pydantic models to each provider's schema format;
- retries with the validation error;
- streaming of partial objects.

If you use one provider that supports constrained decoding, its SDK helper (for example `client.messages.parse` with a Pydantic model) is usually enough. Add business-rule validation in your own code either way.
</details>

<details>
<summary><b>Q27. A teammate wants to use LangChain to classify 2,000 survey responses in a notebook. What do you recommend?</b></summary>

For a one-off or weekly batch job, a framework adds little. Use the provider SDK directly:
- a fixed prompt with the category definitions and a few labelled examples;
- structured output, so each response returns `{category, sentiment, quote}` in a known shape;
- the provider's batch API: half price, results within 24 hours, no rate-limit handling to write;
- prompt caching for the shared instructions.

That is a short script the team can read and rerun.

The work that matters is around the model, not the orchestration:
- **Label a sample first.** Label 100–200 responses by hand and measure agreement with the model per category before trusting the counts. A category the model confuses can shift a percentage by more than the change you are reporting.
- **Keep the outputs auditable.** Store the prompt version and model with the results, so next quarter's numbers are comparable or the change is visible.
- **Report uncertainty.** Give the estimated error rate with the category shares. For important decisions, correct the shares using the confusion matrix from the labelled sample.

A framework is worth adding when the job grows into something with state or many steps: an agent that queries the warehouse, or a pipeline with retrieval over past reports. Even then, the labelled sample and the stored prompt version stay in your own code.
</details>

### Durable execution engines

<details>
<summary><b>Q28. For a long-running agent, when would you use LangGraph checkpoints, DBOS or Temporal?</b></summary>

All three let a run survive a crash and wait days for a person. They differ in what you operate and in what they are built around.

**LangGraph with a Postgres checkpointer** when the agent is the workflow:
- you want its agent features: message state, token streaming, `interrupt`, prebuilt agents, LangSmith tracing;
- the state is one thread per conversation or task, and the graph is mostly model and tool calls;
- you accept that resuming re-runs the interrupted node from its first line.

**DBOS** when you already run Postgres and want durable steps in ordinary Python:
- a function becomes a workflow with a decorator, and no new service is needed: it is a library that writes to your database;
- it suits an agent loop written in plain code, or a pipeline in which one step calls a model;
- with several servers, you need DBOS Conductor or your own setup to move a dead server's workflows to another server.

**Temporal** when the workflows are long or critical and span several services or teams:
- the server detects dead workers through activity timeouts, keeps retry counts, and has a UI to search, inspect and reset workflows;
- the cost is a cluster to operate, or Temporal Cloud to pay for, plus the discipline of deterministic workflow code;
- the history limit (51,200 events or 50 MB) means long agent loops must use Continue-As-New.

Other engines solve the same problem: Restate, Inngest, Prefect, Hatchet and AWS Step Functions. Pydantic AI lists ten engines it can run agents on.

The deciding questions:
- What do you already operate?
- How long do runs last?
- How many services take part?
- Does the team need the agent features or general workflows?

Whichever you pick, side effects still need idempotency keys: every engine runs the interrupted step again ([11.13.7](#11137-the-same-flow-on-dbos-and-temporal)).
</details>

<details>
<summary><b>Q29. Temporal and DBOS require deterministic workflow code. What does that mean, and what breaks if it isn't?</b></summary>

**Why the rule exists.** After a crash, both engines run the workflow code again from its first line. Each call to a step or activity is matched to the record of that call, and the recorded result is returned instead of running the step. The matching works only if the code makes the same calls in the same order every time it runs.

**What breaks it:**
- reading the clock, random numbers, environment variables or a config file in the workflow code itself;
- calling an API or reading a database outside a step;
- iterating over something whose order can change, such as a set of strings;
- deploying a new version of the workflow code while old workflows are still running. Adding, removing or reordering a step changes the sequence for workflows recorded with the old code.

**What happens.** Temporal compares the commands from replay with the history and fails the workflow task with a non-determinism error. The workflow stops making progress until the code is fixed. DBOS checks each step's name against its record and raises `DBOSUnexpectedStepError`, naming the step. Without such a check, a replay could return one step's recorded result to a different step.

**How to follow it:**
- Put every side effect and every changing value in a step or activity. For time and randomness inside Temporal workflow code, use `workflow.now()` and `workflow.random()`, which replay the same values.
- For code changes, use the versioning tools. Temporal has `workflow.patched()` and Worker Versioning. DBOS tags each workflow with the application version it started on and recovers it only on processes running that version; `DBOS.patch()` lets one code version take the old path for old workflows and the new path for new ones.
- Test with replay. Temporal's `Replayer` runs saved histories against new code in CI.

LangGraph's graph API is looser: it restarts the interrupted node, not the whole workflow, so node code does not have to be deterministic. Its functional API has the same rule as DBOS: resume starts at the top of the entrypoint, and side effects and time belong in `@task` functions.
</details>

## 11.13 Code

All scripts are in [`code/11_frameworks/`](code/11_frameworks/) and were run on 13 Dec 2026 on an Apple M3 laptop with Python 3.12, using the versions in [`requirements.txt`](code/11_frameworks/requirements.txt) (LangGraph 1.3.3, langchain-core 1.9.4, llama-index-core 0.14.26, openai-agents 0.27.0, DSPy 3.5.0). They were re-run on 20 Dec 2026 in a fresh virtual environment with those versions, and again with the latest releases (LangGraph 1.3.5, langchain-core 1.9.5, openai-agents 0.28.0, DSPy 3.5.1): the outputs of 11.13.2–11.13.4 were identical, and all 4 tests passed in both. [11.13.7](#11137-the-same-flow-on-dbos-and-temporal) was added on 21 Dec 2026 with dbos 3.9.0 and temporalio 1.38.0, and all 6 tests passed then. No API key was used: the agent demos use scripted models through each framework's model interface, so the frameworks' own runners, state handling and guardrails are exercised, but no real model reasoning is.

### 11.13.1 One retrieval task in three frameworks

File: [`rag_frameworks.py`](code/11_frameworks/rag_frameworks.py). The corpus is the explanatory sections of topics 1–10 of this guide (Q&A, code, link tables and teaching notes removed). Because the corpus is the guide itself, the figures change when topics 1–10 are edited: on 13 Dec 2026 it was 66 sections and 22,079 words, and the output below is from 27 Dec 2026, after more material was added (on 20 Dec it was 69 sections and 30,959 words, on 23 Dec 32,467 words). In the runs since 20 Dec, the sized chunks beat the defaults at a fixed budget each time. One question's answer phrase was a perplexity figure that changed when topic 8 was re-run; it now matches wording instead of a measured number. Each of the 32 questions is paraphrased and has a phrase that the answer contains; a question is a hit if a retrieved chunk contains it. All pipelines use the same embedding model and cosine similarity; only chunking differs.

```python
def langchain_retriever(sections, chunk_size: int | None = None, chunk_overlap: int | None = None):
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.vectorstores import InMemoryVectorStore
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    class MiniLM(Embeddings):
        def embed_documents(self, texts):
            return embed(texts).tolist()

        def embed_query(self, text):
            return embed([text])[0].tolist()

    kwargs = {k: v for k, v in (("chunk_size", chunk_size), ("chunk_overlap", chunk_overlap)) if v is not None}
    splitter = RecursiveCharacterTextSplitter(**kwargs)          # defaults: 4,000 characters, 200 overlap
    docs = splitter.split_documents([Document(page_content=body, metadata={"file": f, "section": h})
                                     for f, h, body in sections])
    store = InMemoryVectorStore.from_documents(docs, MiniLM())
    texts = [d.page_content for d in docs]
    return store, texts, texts                                    # LangChain embeds page_content only


# ---- 3. LlamaIndex -----------------------------------------------------------------------------------------
def llamaindex_retriever(sections, chunk_size: int | None = None, chunk_overlap: int | None = None,
                         embed_metadata: bool = True):
    from llama_index.core import Document, VectorStoreIndex
    from llama_index.core.embeddings import BaseEmbedding
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.schema import MetadataMode

    class MiniLM(BaseEmbedding):
        def _get_text_embedding(self, text):
            return embed([text])[0].tolist()

        def _get_text_embeddings(self, texts):
            return embed(texts).tolist()

        def _get_query_embedding(self, query):
            return embed([query])[0].tolist()

        async def _aget_query_embedding(self, query):
            return self._get_query_embedding(query)

    kwargs = {k: v for k, v in (("chunk_size", chunk_size), ("chunk_overlap", chunk_overlap)) if v is not None}
    splitter = SentenceSplitter(**kwargs)                         # defaults: 1,024 tokens, 200 overlap
    hidden = [] if embed_metadata else ["file", "section"]       # by default metadata is embedded with the text
    docs = [Document(text=body, metadata={"file": f, "section": h}, excluded_embed_metadata_keys=hidden)
            for f, h, body in sections]
    index = VectorStoreIndex.from_documents(docs, embed_model=MiniLM(), transformations=[splitter])
    nodes = list(index.docstore.docs.values())
    return index, [n.get_content() for n in nodes], [n.get_content(metadata_mode=MetadataMode.EMBED) for n in nodes]
```

```text
Corpus: 69 sections, 32,698 words; 32 questions (1 question = 3.1 points); embedder reads 256 tokens

pipeline                                      chunks med tok   >256  hit@3  ctx@3 hit<=400 hit<=1200 build s query ms
plain: 120 words + section heading               372     200    13%    81%    578      59%       91%     1.1      3.9
plain: 120 words, no heading                     372     188     9%    69%    536      59%       81%     1.1      3.9
LangChain defaults (4,000 chars)                  89     612    87%    81%   1696      50%       59%     0.7      4.1
LangChain, 700 chars, 100 overlap                432     141     0%    78%    425      78%       88%     1.0      7.2
LlamaIndex defaults (1,024 tokens)                87     722    90%    81%   1757      62%       66%     1.1      4.7
LlamaIndex, 160 tokens, 30 overlap               474     157     0%    88%    386      88%       94%     1.3      7.9
Some nodes are missing content, skipping them...
LlamaIndex, 160 tokens, metadata not embedded    473     136     0%    81%    384      81%       94%     1.2      8.0
```

`med tok` and `>256` describe the text each embedder receives (for LlamaIndex, the chunk plus its metadata); `>256` is the share longer than the 256 tokens all-MiniLM-L6-v2 reads, and the rest of those chunks is never embedded. `ctx@3` is the average number of tokens in the top 3 chunks. `hit<=400` and `hit<=1200` take chunks in rank order until the next one would exceed that many tokens, always keeping the first, so a single default chunk of about 600 tokens still counts at the 400 budget. LlamaIndex's message about missing content refers to one empty node it skipped.

At top-3 the pipelines look similar (69–88%), because default chunks are more than 4 times longer and so cover more text. With the context capped, chunks sized to the embedder win clearly: at 400 tokens, 78–88% against 50–62%; at 1,200 tokens, 88–94% against 59–66%. The default pipelines need about 1,700 tokens of context to reach the hit rate the small chunks reach with about 400. The plain 120-word chunks (median 200 tokens) reached only 59% at 400 tokens, where usually one or two of them fit, but 91% at 1,200 tokens, so the best size also depends on the budget. Adding the section heading to them raised top-3 from 69% to 81% and the result at 1,200 tokens from 81% to 91%, but made no difference at 400 tokens. Turning off LlamaIndex's metadata embedding lowered its sized-chunk result at 400 tokens from 88% to 81%, so most of its lead over LangChain's sized chunks (78%) came from embedding the section headings rather than from the framework; the remaining difference is 1 question. With 32 questions, one question is 3.1 points, so differences under about 10 points between rows are not reliable; the default-versus-sized gap at a fixed budget is larger than that in all four comparisons. Build times are about 1 s, and query times (4–8 ms) are mostly the time to embed the question on this laptop.

### 11.13.2 LangGraph: crash, resume, retry, fork

File: [`langgraph_durable.py`](code/11_frameworks/langgraph_durable.py)

```python
def plan(state: State) -> dict:
    log("plan")
    return {"sources": ["orders", "payments", "tickets"]}


def fan_out(state: State) -> list[Send]:
    return [Send("search", {"order_id": state["order_id"], "source": s}) for s in state["sources"]]


def search(arg: dict) -> dict:
    log(f"search:{arg['source']}")
    return {"evidence": [f"{arg['source']}: record for {arg['order_id']}"]}


def call_refund_api(state: State) -> dict:
    attempts = sum(1 for line in open(LOG) if line.startswith("call_refund_api")) + 1
    log(f"call_refund_api attempt {attempts}")
    if os.environ.get("CRASH") == "1":
        os._exit(1)                                  # the process dies: no exception handler, no cleanup
    if attempts <= 3:                                # attempt 1 was the crash; 2 and 3 fail; 4 succeeds
        raise ConnectionError("refund API timed out")
    return {"refund_id": "rf_7781"}


def approve(state: State) -> dict:
    decision = interrupt({"question": f"Issue refund {state['refund_id']} for {state['order_id']}?",
                          "evidence": state["evidence"]})
    log(f"approve:{decision}")
    return {"decision": decision}


def finish(state: State) -> dict:
    log("finish")
    return {"result": "refund issued" if state["decision"] == "approve" else "refund cancelled"}


def build(checkpointer):
    g = StateGraph(State)
    g.add_node("plan", plan)
    g.add_node("search", search)
    g.add_node("call_refund_api", call_refund_api,
               retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.01, retry_on=ConnectionError))
    g.add_node("approve", approve)
    g.add_node("finish", finish)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", fan_out, ["search"])
    g.add_edge("search", "call_refund_api")
    g.add_edge("call_refund_api", "approve")
    g.add_edge("approve", "finish")
    g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer)
```

```text
1. child process exited with code 1 inside call_refund_api
   executions so far: plan, search:orders, search:payments, search:tickets, call_refund_api attempt 1
2. resume: next node from checkpoint = ('call_refund_api',)
   update from call_refund_api: {'refund_id': 'rf_7781'}
   update from __interrupt__: Issue refund rf_7781 for A1001?
   executions after resume: call_refund_api attempt 2, call_refund_api attempt 3, call_refund_api attempt 4
3. resumed with 'approve' -> refund issued; evidence 3 items
4. time travel: 7 checkpoints saved. Resuming the checkpoint before approval with 'reject' -> refund issued (the stored 'approve' answer is replayed)
   update_state(as_node='approve') with 'reject', then continue -> refund cancelled
   latest state on the thread: refund cancelled; 11 checkpoints; 'finish' ran 3 times
5. loop stopped: GraphRecursionError: Recursion limit of 6 reached without hitting a stop condition. You can increase the limit by setting the `recursion_limit` config key.
```

1. The child process ran the plan and the three parallel searches, then died inside `call_refund_api` with `os._exit`, which skips all cleanup.
2. The parent opened the same SQLite file: the next node was `call_refund_api`, and the plan and searches did not run again. The refund API then failed twice with `ConnectionError`; the node's `RetryPolicy` ran it a third time, and it succeeded. The run stopped at the approval interrupt.
3. Resuming with "approve" finished the run with all three search results in `evidence`, merged by the `operator.add` reducer.
4. Invoking the earlier checkpoint with `Command(resume="reject")` did not change the outcome: the checkpoint already held the "approve" answer, which was replayed, and `finish` ran again. `update_state(..., as_node="approve")` created a fork with the decision changed, which ended in "refund cancelled" and became the thread's latest state. `finish` ran three times in total, so any side effect in it would have happened three times. There is a second way to get a new decision: invoke the old checkpoint with `None` instead of `Command(resume=...)`. The run then pauses at the interrupt again, and `Command(resume="reject")` on the thread ends in "refund cancelled" (checked on 27 Dec 2026 with LangGraph 1.3.3).
5. A graph whose only edge loops back stopped at the recursion limit of 6.

The run uses `durability="sync"` so the checkpoint before the crash is on disk; with the default `"async"`, one or more finished steps can be lost in a crash and would run again. The steps of this demo take almost no time, which makes that more likely than with real steps that take seconds.

### 11.13.3 OpenAI Agents SDK with a scripted model

File: [`agents_sdk_demo.py`](code/11_frameworks/agents_sdk_demo.py)

```python
@function_tool
def lookup_order(order_id: str) -> str:
    """Look up an order's status and total by its id."""
    CALLS.append(f"lookup_order({order_id})")
    return json.dumps(ORDERS.get(order_id, {"error": "not found"}))


async def check_card_numbers(ctx, agent, user_input) -> GuardrailFunctionOutput:
    await asyncio.sleep(0.05)                        # stands in for a classifier or moderation call
    text = user_input if isinstance(user_input, str) else json.dumps(user_input)
    found = bool(re.search(r"\b(?:\d[ -]?){13,16}\b", text))
    return GuardrailFunctionOutput(output_info={"card_number": found}, tripwire_triggered=found)


no_card_numbers = input_guardrail(check_card_numbers, name="no_card_numbers")              # default: in parallel
no_card_numbers_first = input_guardrail(check_card_numbers, name="no_card_numbers", run_in_parallel=False)
def build(model: Model, guardrail=no_card_numbers) -> Agent:
    refund_agent = Agent(name="refund_agent", handoff_description="Handles refund requests",
                         instructions="Look up the order, then decide the refund.", tools=[lookup_order],
                         model=model)
    return Agent(name="triage_agent", instructions="Route the customer to the right specialist.",
                 handoffs=[refund_agent], input_guardrails=[guardrail], model=model)
```

```text
'I want a refund for order A1001'    -> [refund_agent] Refund of $120.00 for A1001: approved.  tools: ['lookup_order(A1001)']
'Refund order A1002 please'          -> [refund_agent] Refund of $45.00 for A1002: not possible until delivery.  tools: ['lookup_order(A1002)']
'hello'                              -> [triage_agent] I can help with orders and refunds. What is your order id?  tools: -
card number, guardrail in parallel   -> blocked {'card_number': True}; before the block: 1 model calls, tools -
card number, guardrail first         -> blocked {'card_number': True}; before the block: 0 model calls, tools -
model that keeps calling tools       -> MaxTurnsExceeded after 3 tool calls: Max turns (4) exceeded
```

The scripted model plays both agents: the triage agent hands refund requests off, the refund agent calls `lookup_order` through the SDK's tool runner and answers from the result, and a greeting stays with the triage agent. Both guardrail modes block the card number; with the default parallel mode the model had already received the message once, and with `run_in_parallel=False` it was never called. The guardrail sleeps 50 ms to stand in for a classifier call, so the scripted model answered first. Without the sleep, the result is different: on 27 Dec 2026, in 20 runs each, the model received the card number 20 times with the 50 ms guardrail, 0 times with the same check and no sleep, and 0 times with `run_in_parallel=False`. In the SDK's runner (0.27, and unchanged in 0.28), parallel mode gathers the guardrail and the first model call and waits for both before acting on the model's output, so the handoff was not executed; the cost of parallel mode is that the input, and the tokens for that call, were sent to the model. A model that keeps calling tools is stopped by `max_turns`.

### 11.13.4 DSPy signatures and optimizers

File: [`dspy_demo.py`](code/11_frameworks/dspy_demo.py)

```python
class Route(dspy.Signature):
    """Classify a customer message for a support system."""
    message: str = dspy.InputField()
    intent: Literal["refund", "track", "cancel", "other"] = dspy.OutputField()
    order_id: str = dspy.OutputField(desc="order id like A1001, or 'none'")


TRAIN = [dspy.Example(message=m, intent=i, order_id=o).with_inputs("message") for m, i, o in [
    ("I want my money back for A1001", "refund", "A1001"), ("where is B2002?", "track", "B2002"),
    ("cancel C3003 now", "cancel", "C3003"), ("do you sell gift cards", "other", "none")]]


def exact(example, pred, trace=None) -> bool:
    return pred.intent == example.intent and pred.order_id == example.order_id
```

```text
prediction: {'intent': 'refund', 'order_id': 'A1001', 'reasoning': 'The customer asks for money back.'}

prompt DSPy built from the signature (system message):
Your input fields are:
1. `message` (str):
Your output fields are:
1. `plan` (str): A short plan for solving the task.
2. `intent` (Literal['refund', 'track', 'cancel', 'other']): 
3. `order_id` (str): order id like A1001, or 'none'
Output format (replace placeholders):
<plan>
{plan}
</plan>

<intent>
{intent}        # note: the value you produce must exactly match (no extra characters) one of: refund; track; cancel; other
</intent>

<order_id>
{order_id}
</order_id>
In adhering to this structure, your objective is: 
        Classify a customer message for a support system.
Bootstrapped 1 full traces after 3 examples for up to 1 rounds, amounting to 4 attempts.

BootstrapFewShot: 1 demo generated by the program and passing the metric (DummyLM always says 'refund A1001', so only that example passes), plus 3 labelled examples used as-is
```

The system message is generated from the signature: field names, types, the field description, the allowed values of the `Literal`, and the docstring as the objective. Without a model that reasons natively, `ChainOfThought` asks for a `plan` field first and exposes it as `.reasoning`. `BootstrapFewShot` keeps demos produced by the program that pass the metric and fills the remaining slots with labelled examples. DummyLM shows the wiring only; measuring whether optimization helps needs a real model and a held-out set.

### 11.13.5 Import time and per-call overhead

File: [`overhead.py`](code/11_frameworks/overhead.py)

```text
import                          ms (minus interpreter start)
plain Python (baseline)                                    8   (interpreter start itself)
langchain_core.runnables                                  49
langgraph.graph                                          346
llama_index.core                                         524
agents (OpenAI Agents SDK)                               388
dspy                                                     293

3-step pipeline                      µs per call
plain function calls                         0.2
LangChain LCEL chain                       150.6
LangGraph, no checkpointer                 328.9
LangGraph, InMemorySaver                   727.0
LlamaIndex Workflow (async)                873.3
```

Import times vary between runs and machines: the run on 13 Dec 2026 measured 460–780 ms for the four heavier frameworks, and three runs on 20 Dec 2026 measured 290–525 ms, within 1% of each other. The heavier frameworks take 0.3–0.8 s to import, which matters for serverless cold starts, CLIs and test suites, and not for long-running servers. Per-call overhead is 0.15–0.9 ms for three trivial steps: far below a model call (hundreds of milliseconds to seconds), so it is not a reason to avoid a framework. A checkpointer multiplies LangGraph's overhead by about 2.2 because it serialises state after every step.

### 11.13.6 Tests

File: [`test_frameworks.py`](code/11_frameworks/test_frameworks.py)

```python
def test_langgraph_resumes_after_a_crash_without_rerunning_finished_nodes(tmp_path):
    out = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, "langgraph_durable.py")],
                         env={**os.environ, "WORK_DIR": str(tmp_path)}, capture_output=True, text=True, check=True)
    log = (tmp_path / "executions.log").read_text().splitlines()
    assert log.count("plan") == 1 and log.count("search:orders") == 1          # not repeated after the crash
    assert [l for l in log if l.startswith("call_refund_api")][-1] == "call_refund_api attempt 4"
    assert "refund issued" in out.stdout and "-> refund cancelled" in out.stdout
    assert "GraphRecursionError" in out.stdout


def test_agents_sdk_handoff_tool_guardrail_and_turn_limit():
    import agents_sdk_demo as d
    from agents import InputGuardrailTripwireTriggered, MaxTurnsExceeded, Runner

    result = asyncio.run(Runner.run(d.build(d.ScriptedModel()), "refund for A1001 please"))
    assert result.last_agent.name == "refund_agent" and "approved" in result.final_output
    d.MODEL_CALLS[0] = 0
    with pytest.raises(InputGuardrailTripwireTriggered):
        asyncio.run(Runner.run(d.build(d.ScriptedModel(), d.no_card_numbers_first), "refund, card 4111 1111 1111 1111"))
    assert d.MODEL_CALLS[0] == 0                     # the blocking guardrail ran before any model call
    with pytest.raises(MaxTurnsExceeded):
        asyncio.run(Runner.run(d.build(d.ScriptedModel(always_call_tool=True)), "refund A1001", max_turns=3))
```

```text
$ pytest -q test_frameworks.py
6 passed in 23.00s
```

The tests run the crash-and-resume script in a temporary directory and check from the execution log that finished nodes ran once and the refund node succeeded on its fourth attempt; check the handoff, that the blocking guardrail stops the run before any model call, and the turn limit; check that every question's phrase exists in the corpus and that the corpus holds only explanatory sections of topics 1–10, that sized chunks fit the embedder, and that they beat the defaults at a 400-token budget; check that DSPy turns the signature's allowed values into the prompt and parses typed outputs; and check, for DBOS and for Temporal, that the plan and searches ran once, the refund call succeeded on attempt 4, and the workflow code ran again after the crash (added 21 Dec 2026; the Temporal case downloads the dev server on its first run).

### 11.13.7 The same flow on DBOS and Temporal

File: [`durable_engines.py`](code/11_frameworks/durable_engines.py)

This is the refund flow from [11.13.2](#11132-langgraph-crash-resume-retry-fork) on two durable-execution engines, with the same test. A process dies with `os._exit` inside `call_refund_api`, a new process takes over, and `executions.log` shows what ran again.
- **DBOS** is a library. It stores state in a database: SQLite here, and Postgres, which DBOS recommends for production.
- **Temporal** is a server, here the local dev server that the SDK downloads on first run, plus worker processes that run your code.

The steps are the same functions as in 11.13.2, decorated with `@DBOS.step()` or `@activity.defn`. The workflows:

```python
@DBOS.workflow()
def refund(order_id: str) -> str:
    log("workflow body")                             # not a step: runs again on every recovery and fork
    evidence = [search(order_id, source) for source in plan()]
    refund_id = call_refund_api(order_id)
    decision = DBOS.recv("approval", timeout_seconds=60)        # durable wait for a message; None on timeout
    log(f"approve:{decision}")
    return finish(decision)


@workflow.defn
class Refund:
    ...
    @workflow.run
    async def run(self, order_id: str) -> str:
        log(f"workflow body (replaying={workflow.unsafe.is_replaying()})")
        timeout = {"start_to_close_timeout": timedelta(seconds=2)}     # how soon the server notices a dead worker
        sources = await workflow.execute_activity(t_plan, **timeout)
        evidence = await asyncio.gather(*[workflow.execute_activity(t_search, args=[order_id, s], **timeout)
                                          for s in sources])
        refund_id = await workflow.execute_activity(
            t_call_refund_api, order_id, **timeout,
            retry_policy=RetryPolicy(maximum_attempts=4, initial_interval=timedelta(milliseconds=10),
                                     backoff_coefficient=1.0))
        await workflow.wait_condition(lambda: self.decision is not None)    # durable wait for a signal
        log(f"approve:{self.decision}")
        return await workflow.execute_activity(t_finish, self.decision, **timeout)
```

```text
DBOS (a library; state in a SQLite file)
1. child process exited with code 1 inside call_refund_api
   executions so far: workflow body, plan, search:orders, search:payments, search:tickets, call_refund_api attempt 1
2. DBOS.launch() recovered the workflow. Executions after recovery: workflow body, call_refund_api attempt 2, call_refund_api attempt 3, call_refund_api attempt 4, approve:approve, finish
3. sent 'approve' -> refund issued. Recorded steps: 1 plan, 2 search, 3 search, 4 search, 5 call_refund_api, 6 DBOS.recv, 7 DBOS.sleep, 8 finish
4. fork_workflow from step 6 (DBOS.recv), sent 'reject' -> refund cancelled
   executions in the fork: workflow body, approve:reject, finish
   in total: 'workflow body' ran 3 times, 'plan' 1 time, 'finish' 2 times

Temporal (a server that stores the event history, plus worker processes)
1. worker process exited with code 1 inside call_refund_api
   executions so far: workflow body (replaying=False), plan, search:orders, search:payments, search:tickets, call_refund_api attempt 1
2. a new worker took over. Executions after the crash: workflow body (replaying=True), call_refund_api attempt 2, call_refund_api attempt 3, call_refund_api attempt 4, approve:approve, finish
3. signal 'approve' -> refund issued
   the server's history for this workflow has 41 events
```

The run takes about 11 seconds once the dev server is downloaded. Three runs on 21 Dec 2026 gave the same output, with dbos 3.9.0 and temporalio 1.38.0 (Temporal CLI 1.11.0, Server 1.33.0).

**DBOS**
1. **Finished steps did not run again**, as in LangGraph: the plan and the three searches ran once.
2. **The workflow function ran again from its first line.** "workflow body" appears again after the crash. On recovery, DBOS calls the workflow function again with its recorded inputs. Each step call first checks the database and, if that step already has a recorded result, returns it without running the step. Code between steps runs again, so the workflow function must be deterministic: on every run it must call the same steps in the same order. Anything that varies, such as the time, random numbers, API calls or database reads, belongs in a step. LangGraph restarts the node that was interrupted, not the whole graph.
3. **The retry budget started again after the crash.** By default DBOS retries a step in memory and records only its final result. The new process made attempts 2, 3 and 4 under `max_attempts=3`, so the attempt that died was not counted. With `durable_retries=True`, every attempt is recorded as its own step; in a test run the attempt that was running when the process died was still not counted.
4. **The approval is a message in the database.** `DBOS.send` stores it until the workflow's `DBOS.recv` reads it, so the demo sends "approve" before the workflow reaches `recv`. A reviewer can answer while no process is running. Step 7, `DBOS.sleep`, is the durable timer behind `recv`'s 60-second timeout.
5. **A fork re-runs everything from its start step.** `fork_workflow(id, 6)` created a new workflow with a new id. It copied steps 1–5 and ran from step 6, so the refund API was not called again, but the workflow body, the approval and `finish` ran again. This is the DBOS version of LangGraph's `update_state` fork, and the same warning applies: a side effect in a step after the fork point happens twice.

**Temporal**
1. **The server noticed the crash through a timeout.** Temporal can't see a worker die. It retries the activity when `start_to_close_timeout` (2 s here) runs out. A long activity should send heartbeats, with a heartbeat timeout, so a crash is noticed sooner.
2. **The server counts the attempts.** `activity.info().attempt` came from the server, so the attempt that died was attempt 1, and `maximum_attempts=4` covered the crash, two failures and the success. In LangGraph and DBOS the count restarts in the new process. Temporal's default retry policy has no maximum, so set `maximum_attempts` or a `schedule_to_close_timeout` on calls that can fail for good.
3. **The new worker replayed the history.** It had no state in memory, so it ran the workflow code from the start (`replaying=True`). Each `execute_activity` call whose result was already in the history returned that result without running the activity. This is the same idea as in DBOS, with a stricter check. If replayed code issues different commands from the history (for example after a code change or a call to `datetime.now()`), the workflow fails with a non-determinism error. The Python SDK runs workflow code in a sandbox that blocks common sources of non-determinism. The demo turns the sandbox off only so the workflow body can write to the log file.
4. **The approval is a signal.** The demo sends it as soon as the new worker starts. The server records it in the history, and `wait_condition` sees it when the workflow gets there.
5. **The history grows with every event.** This short run recorded 41 events. Temporal warns at 10,240 events or 10 MB and stops a workflow at 51,200 events or 50 MB, so a long agent loop uses Continue-As-New to start a fresh history.

The demo sets `sticky_queue_schedule_to_start_timeout` to 1 s. After a crash, the server keeps offering the workflow to the dead worker until this timeout passes. The default is 10 s, and in a first version of the demo it delayed the approval by 10 s.

| | LangGraph checkpointer ([11.13.2](#11132-langgraph-crash-resume-retry-fork)) | DBOS | Temporal |
| --- | --- | --- | --- |
| What you run | A library and a database (Postgres, SQLite) | A library and a database (Postgres, SQLite) | A server cluster or Temporal Cloud, plus your workers |
| What is recorded | Graph state after each step | Each step's result | Every event: activities scheduled and completed, signals, timers |
| After a crash | The interrupted node runs again from its first line | The workflow function runs again; recorded steps return their results | Workers replay the history; completed activities return their results |
| Rules for your code | Nodes safe to run again | Workflow function deterministic; steps safe to run again | Workflow code deterministic (checked on replay); activities safe to run again |
| Who restarts the work | Your code resumes the thread | `DBOS.launch()` on restart; DBOS Conductor or your own setup with several servers | The server, through activity timeouts |
| Retry count after a crash | Starts again | Starts again | Kept by the server |
| Waiting for a person | `interrupt`, `Command(resume=...)` | `DBOS.recv`, `DBOS.send` | Signal, `wait_condition` |
| Going back | `get_state_history`, `update_state` fork | `fork_workflow`, `rewind_workflow` | Reset |
| Agent features | Message state, token streaming, prebuilt agents, LangSmith | None: general Python | None: general code; integrations for the OpenAI Agents SDK and Pydantic AI |

None of the three makes a side effect happen exactly once. Each runs the interrupted step again, so the refund call still needs an idempotency key ([topic 10](10-backend.md#107-queues-background-jobs-and-webhooks)). How to choose is in Q28.

## 11.14 Build project

**Build the same document Q&A agent twice, without and with a framework, and compare.**

1. Take the RAG system from [topic 2](02-rag-and-retrieval-metrics.md) and the backend from [topic 10](10-backend.md). Add one action: "open a support ticket", which needs human approval.
2. Version A, plain code: the provider SDK, your own agent loop with a step limit, retrieval with permission filters, approval stored as a row in Postgres and resumed by an API call.
3. Version B, LangGraph (or `create_agent` with middleware): the same tools exposed as an MCP server, a Postgres checkpointer, `interrupt` for approval, `RetryPolicy` on the ticket tool, an idempotency key for ticket creation.
4. Ingest with LlamaIndex using chunk sizes matched to your embedding model; confirm with the budgeted hit-rate measure from [11.13.1](#11131-one-retrieval-task-in-three-frameworks).
5. Write fake-model tests for both versions, and run the same evaluation set (answer correctness, citation accuracy, correct use of the ticket tool) against a real model.
6. Kill each version mid-run and resume; check that no ticket is created twice.
7. Trace both with Langfuse or LangSmith.

Done when: a table compares the two versions on evaluation scores, p50/p95 latency, tokens per task, lines of code, crash recovery, and time to add a second action, with a recommendation for which one you would maintain.

## Teaching notes

For a lead teaching this topic to analysts and data scientists who have used pandas, scikit-learn and perhaps Airflow or dbt, and who now see LangChain or LlamaIndex in every tutorial.

### Before you start

- **From topic 2:** chunking, embeddings and retrieval metrics. **From topic 3:** the agent loop and MCP. **From topic 10:** idempotency and background jobs. This topic assumes all three, because frameworks package them.
- **What they already know maps directly:**

| What they know | The framework idea |
| --- | --- |
| An Airflow DAG: tasks, dependencies, retries, state in a metadata database | A LangGraph graph: nodes, edges, `RetryPolicy`, state in a checkpointer |
| Re-running a failed Airflow task, which must not duplicate its output | A node that runs again after a crash or resume, so its side effects must be idempotent |
| scikit-learn's default hyperparameters, which work but are rarely best | Framework defaults (chunk size, top-k, prompt templates) that decide quality before any tuning |
| A grid search over hyperparameters against a validation metric | DSPy optimizers searching instructions and examples against a metric |
| Pinning library versions so a model retrains the same way | Pinning framework versions and running the eval set on every upgrade |

- **Terms to explain the first time they appear:**
  - an orchestration framework against a library;
  - a checkpoint and a thread id;
  - an interrupt;
  - a handoff;
  - a guardrail;
  - a scripted (fake) model for tests.

### Common misconceptions

| Belief | What is true | Where |
| --- | --- | --- |
| A framework is required to build an LLM application | Most patterns in this guide take 100–200 lines without one. Use a framework where it removes real work: durable state, ingestion, tracing | [11.1](#111-do-you-need-a-framework) |
| The framework's defaults are reasonable starting points | 87–90% of default chunks were longer than the embedder reads; within 400 tokens of context they found the answer for 50–62% of questions against 78–88% for sized chunks | [11.13.1](#11131-one-retrieval-task-in-three-frameworks) |
| Higher top-k hit rate means better retrieval | Bigger chunks cover more text per hit. Compare at a fixed token budget | Q13 |
| A durable-execution engine resumes at the line where the process died | DBOS and Temporal run the workflow code again from its first line and return recorded results for finished steps; LangGraph runs the interrupted node again from its start | [11.13.7](#11137-the-same-flow-on-dbos-and-temporal), Q29 |
| A checkpointer means each step runs exactly once | Steps after the last saved checkpoint run again after a crash, and resuming an interrupt re-runs its node from the start | [11.4](#114-langchain-and-langgraph), Q7, Q8 |
| A guardrail keeps data away from the model | In the OpenAI Agents SDK's default parallel mode, the model can already have received the card number when the guardrail blocks the run. It did when the guardrail took 50 ms, and it didn't when the guardrail was instant | [11.13.3](#11133-openai-agents-sdk-with-a-scripted-model) |
| Framework overhead makes applications slow | 0.15–0.9 ms per call against hundreds of milliseconds for a model call. Import time (0.3–0.5 s) matters only for cold starts and CLIs | [11.13.5](#11135-import-time-and-per-call-overhead) |

### The hardest idea, explained

**What a checkpointer guarantees, and what it doesn't.**

Start with Airflow, which many data teams run. A DAG has tasks; Airflow records each task's state in its metadata database. If the scheduler dies halfway, the tasks marked successful are not run again; the task that was running when it died is retried. So every task must be safe to run twice: an `INSERT` task that half-finished will insert the same rows again unless it is written as a `MERGE`.

A LangGraph checkpointer gives an agent the same structure. The graph's state is saved after each step under a thread id, and a new process can open the same database and continue. In [11.13.2](#11132-langgraph-crash-resume-retry-fork), a process killed inside the refund node resumed without re-running the plan or the three searches.

Three details decide what "continue" means:
- **Durability mode.** The demo uses `"sync"`: the checkpoint is written before the next step starts.
  - With the default, `"async"`, the write happens in the background, so a crash can lose it. In five runs, the resume re-ran different steps each time: sometimes the plan, two or three of the searches, and always the refund call.
  - With `"exit"`, nothing is saved until the run ends, and the resume had nothing to continue from (exercise 2).
- **The step that was running re-runs from its start.** The refund node ran again after the crash; that is correct, and it is why the refund API call needs an idempotency key ([topic 10](10-backend.md#107-queues-background-jobs-and-webhooks)).
- **Interrupts re-run their node too.** Resuming an approval re-runs the node from its first line, with `interrupt` returning the decision. An email sent before the `interrupt` line goes out twice.

The rule is the same as for an Airflow task: a checkpointer decides where a run restarts, not how many times a side effect happens. Idempotency is still your job.

### Exercises

**1. By hand: what the embedder sees, and what fits in the budget.** In [11.13.1](#11131-one-retrieval-task-in-three-frameworks), LlamaIndex's default chunks have a median of 722 tokens and all-MiniLM-L6-v2 reads 256. The sized chunks have a median of 157 tokens. (a) What share of a median default chunk is never embedded? (b) With a 400-token context budget (chunks taken in rank order until the next one would exceed it, always keeping the first), how many default chunks and how many sized chunks fit? (c) Why can the defaults still score well at top-3?

<details>
<summary>Answer</summary>

- **(a)** 1 − 256/722 = **65%** of the chunk is cut off before embedding. Its vector describes only the first 256 tokens, so a question about the rest of the chunk has to match on unrelated text.
- **(b) Default chunks:** **1** chunk, which already exceeds the budget; the rule keeps it anyway. **Sized chunks:** **2** (314 tokens). A third would bring it to 471.
- **(c)** Three default chunks average about 1,760 tokens, more than 4 times the text of three sized chunks (about 386). A chunk can contain the answer phrase even when its embedding matched something else in it. That is why the comparison uses a fixed budget: the budget is what you pay for and what the model has to read.

</details>

**2. Change a script: the durability mode.** In [`langgraph_durable.py`](code/11_frameworks/langgraph_durable.py), the child process that crashes runs with `durability="sync"` (in `if __name__ == "__main__":`, the `--child` branch). Change it to `"async"`, then to `"exit"`. Predict for each which nodes run again after the crash.

<details>
<summary>Answer</summary>

Run on 20 Dec 2026, five times with `"async"`. "Executions after resume" lists the nodes that ran after the crash:

```text
sync   next = ('call_refund_api',)   after resume: call_refund_api x3 (the documented run)
async  next = ()                     after resume: plan, search:payments, search:tickets, search:orders, call_refund_api x3
async  next = ()                     after resume: search:orders, search:payments, search:tickets, call_refund_api x3
async  next = ('search', 'search')   after resume: search:orders, search:tickets, call_refund_api x3
exit   next = ()                     langgraph.errors.EmptyInputError: Received no input for __start__
```

- **`"sync"`:** only the node that was running repeats.
- **`"async"`:** what repeats depends on which background writes reached the disk before the process died. That differed between runs: in one run even the plan re-ran, in others two or three searches.
- **`"exit"`:** no checkpoint was written, so there is nothing to resume. The caller would have to start the run again from its input.

Use `"sync"` for steps with side effects or expensive model calls. Accept `"async"` where re-running the last few steps is cheap and safe.

</details>

**3. Design: pick the stack for an analytics assistant.** The BI team wants an assistant in Slack that answers questions such as "what was churn by region last quarter?" It writes SQL against the warehouse, runs it read-only, and replies with a table and a sentence. Later, it should be able to schedule a dashboard refresh, which needs a manager's approval and can wait a day. Which framework, if any, at each stage?

<details>
<summary>Answer</summary>

- **Stage 1, questions only: no framework.**
  - Use the provider SDK with a tool loop of about 100 lines, as in [topic 3](03-ai-agents-memory-and-mcp.md).
  - Tools: `list_tables`, `describe_table`, `run_sql`. `run_sql` uses a read-only role, a row limit and a timeout.
  - Return the result table with structured output (Q26).
  - Each question finishes in seconds, so nothing needs to survive a crash.
  - Write the tools as an MCP server, so the same tools work from Claude, an IDE or a later framework.
- **Measure before adding anything:**
  - Build 50–100 real questions with SQL checked by an analyst, and score the answers by comparing result sets, not SQL text.
  - Trace every run: question, SQL, rows, answer.
- **Stage 2, approval for refreshes: add durable state.** A request that waits a day for a manager needs a persisted pause and a resume from another process. That is what LangGraph with a Postgres checkpointer provides:
  - an `interrupt` before scheduling;
  - the refresh call after it, with an idempotency key.
  - A plain alternative is an approvals table plus a background job ([topic 10](10-backend.md)). That is fine if this is the only long-running action.
- **Not needed:** a multi-agent framework. One agent with four tools is easier to debug, and the eval would show whether splitting helps.
- **Throughout:**
  - Pin versions and run the eval on every upgrade.
  - Keep the prompts, the SQL tools and the eval set in your own code, so the framework holds only the orchestration.
  - Check the security points from [topic 7](07-ai-security.md) Q27 (text-to-SQL).

</details>

### How to check understanding

Ask these in a 1:1. A good answer includes the points listed.

1. **"Why might the same RAG pipeline get worse when you switch from plain code to LlamaIndex, with no other change?"**
   - Different defaults: chunk size against the embedder's limit, top-k, and metadata embedded with the text.
   - Measure retrieval at a fixed token budget before and after.
2. **"After a deploy restarted the workers, some customers got two refund emails from the agent. Where do you look?"**
   - Which node sends the email, and whether it sits before an `interrupt` or after the last checkpoint.
   - The durability mode.
   - Whether the email call has an idempotency key.
   - A checkpointer doesn't prevent re-execution.
3. **"When would you choose the OpenAI Agents SDK, the Claude Agent SDK or LangGraph?"**
   - A standard tool-calling agent with handoffs: an agent SDK.
   - An agent that works in files and a shell: the Claude Agent SDK.
   - Custom control flow, long pauses or crash recovery: LangGraph.
   - Back the choice with an eval and traces, and keep the tools in MCP or plain functions.

---

[← Back to contents](README.md) · Previous: [← 10. Backend](10-backend.md) · Next: [12. Interpretability →](12-interpretability.md)
