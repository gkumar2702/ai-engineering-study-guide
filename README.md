# AI Engineering Study Guide

Study notes for AI engineer, applied scientist and senior data scientist interviews. Each topic has the key concepts, primary sources to read, interview questions with model answers (click a question to show its answer), and runnable Python code with its output.

The topics come from a curated list of 160+ concepts across 8 areas, plus 7 design patterns and a 12-stage roadmap ([source list](https://github.com/gkumar2702/interview_prep/blob/main/ai-engineering-study-topics.md)).

## Contents

| # | Topic | Start with | Status |
| --- | --- | --- | --- |
| 1 | [LLM basics](01-llm-basics.md) | Tokenization, transformers, self-attention | Done: 24 concepts, 21 Q&A, 5 code samples |
| 2 | [RAG and retrieval metrics](02-rag-and-retrieval-metrics.md) | Embeddings, cosine similarity, chunking | Done: 22 concepts, 22 Q&A, 7 code samples |
| 3 | AI agents, memory and MCP | Tool calling, agent loop, ReAct | Planned |
| 4 | Evals | Golden datasets, error analysis, LLM as a judge | Planned |
| 5 | Seven AI engineering design patterns | RAG, caching, guardrails | Planned |
| 6 | AI system design | Model routing, fallbacks, semantic caching | Planned |
| 7 | AI security | Prompt injection, indirect injection, jailbreaks | Planned |
| 8 | Deployment and inference | API vs self-hosting, vLLM, continuous batching | Planned |
| 9 | Fine-tuning and adaptation | Fine-tune vs RAG vs prompt, LoRA, DPO | Planned |
| 10 | Backend for AI engineers | HTTP and REST, API design, auth | Planned |
| 11 | Frameworks | LangGraph, LlamaIndex, vLLM | Planned |

### Topic 1: LLM basics
[1.1 Request flow](01-llm-basics.md#11-how-one-request-flows-through-the-model) · [1.2 Key concepts](01-llm-basics.md#12-key-concepts) · [1.3 Formulas](01-llm-basics.md#13-core-formulas) · [1.4 Read and watch](01-llm-basics.md#14-read-and-watch) · [1.5 Interview Q&A](01-llm-basics.md#15-interview-qa) · [1.6 Code](01-llm-basics.md#16-code) · [1.7 Build project](01-llm-basics.md#17-build-project)

### Topic 2: RAG and retrieval metrics
[2.1 Pipeline](02-rag-and-retrieval-metrics.md#21-the-rag-pipeline) · [2.2 Key concepts](02-rag-and-retrieval-metrics.md#22-key-concepts) · [2.3 Formulas](02-rag-and-retrieval-metrics.md#23-core-formulas) · [2.4 Metrics worked by hand](02-rag-and-retrieval-metrics.md#24-retrieval-metrics-worked-by-hand) · [2.5 Read and watch](02-rag-and-retrieval-metrics.md#25-read-and-watch) · [2.6 Interview Q&A](02-rag-and-retrieval-metrics.md#26-interview-qa) · [2.7 Code](02-rag-and-retrieval-metrics.md#27-code) · [2.8 Build project](02-rag-and-retrieval-metrics.md#28-build-project)

## How to use this guide

1. Work through the topics in order; each builds on the one before.
2. Read the key concepts table, then at least the first two sources in "Read and watch".
3. Answer each interview question out loud before opening it.
4. Run the code, change one parameter, and predict the output before you run it again.
5. Finish each topic with its build project.

## Running the code

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd code/02_rag && python hybrid_eval.py
```

Scripts that call a model use the Anthropic SDK and need `ANTHROPIC_API_KEY` set. Each topic file says which samples were run and which were only syntax-checked.

## Repository layout

```text
.
├── README.md                          this file
├── 01-llm-basics.md
├── 02-rag-and-retrieval-metrics.md
├── code/
│   ├── 01_llm_basics/                 BPE, attention, sampling, KV cache, structured output
│   └── 02_rag/                        chunking, BM25, HNSW, hybrid + rerank eval, citations, pgvector
└── requirements.txt
```
