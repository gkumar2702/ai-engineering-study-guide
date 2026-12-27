# Study guide, week 2: RAG and retrieval metrics

**18–24 January 2027** · [Topic file](../02-rag-and-retrieval-metrics.md) · [All study guides](README.md) · [Dated plan](../STUDY_GUIDE.md#dated-plan-11-january-to-11-april-2027)

By Sunday you should be able to:

- draw a RAG pipeline and say what can go wrong at each step
- explain why keyword and vector search are combined, then reranked
- compute Recall@K, MRR and nDCG by hand
- find out whether a wrong answer came from retrieval or from the model

Register for Kaggle's [5-Day AI Evaluation Intensive](https://www.kaggle.com/competitions/5-day-ai-evaluation-intensive-course-with-google/overview), which runs next week. It needs a phone-verified account.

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

- [ ] Watch first: [IBM: What is RAG?](https://www.youtube.com/watch?v=T-D1OfcDW1M) (7 min)
- [ ] Cover the "What is true" column of [Common misconceptions](../02-rag-and-retrieval-metrics.md#common-misconceptions) and answer each one
- [ ] Read [2.1 The RAG pipeline](../02-rag-and-retrieval-metrics.md#21-the-rag-pipeline)
- [ ] Read [2.2 Key concepts](../02-rag-and-retrieval-metrics.md#22-key-concepts). Write down each term you can't explain in one sentence
- [ ] Watch the lesson video: [RAG Explained: Chunking, Vector Search, Reranking and Evaluation, Step by Step](https://youtu.be/8ybST_Ywjqs) (33 min)

## 2. Depth and videos

- [ ] Read [the hardest idea](../02-rag-and-retrieval-metrics.md#the-hardest-idea-explained): "Why retrieval has two stages, and what each stage is for"
- [ ] Read [2.3 Core formulas](../02-rag-and-retrieval-metrics.md#23-core-formulas)
- [ ] Read [2.4 Retrieval metrics, worked by hand](../02-rag-and-retrieval-metrics.md#24-retrieval-metrics-worked-by-hand)
- [ ] Videos: IBM, What is a vector database (8 min); Jerry Liu, production RAG (19 min); a few parts of RAG From Scratch. Links are in [Read and watch](../02-rag-and-retrieval-metrics.md#25-read-and-watch)

## 3. MOOC part

- [ ] [LLM Zoomcamp module 1, part 1 (RAG)](../02-rag-and-retrieval-metrics.md#moocs-full-online-courses) (about 2 h). Lecture details are in the [MOOC plan](../STUDY_GUIDE.md#moocs-weekly-parts-and-full-courses)

## 4. Code and exercises

Run each script, compare your output with the page, change one parameter and predict the result first.

- [ ] [2.7.1 Chunking with sentence overlap](../02-rag-and-retrieval-metrics.md#271-chunking-with-sentence-overlap)
- [ ] [2.7.2 BM25 from scratch](../02-rag-and-retrieval-metrics.md#272-bm25-from-scratch)
- [ ] [2.7.3 Dense retrieval with an HNSW index (FAISS)](../02-rag-and-retrieval-metrics.md#273-dense-retrieval-with-an-hnsw-index-faiss)
- [ ] [2.7.4 Retrieval metrics](../02-rag-and-retrieval-metrics.md#274-retrieval-metrics)
- [ ] [2.7.5 Hybrid search with RRF, cross-encoder reranking, and an evaluation](../02-rag-and-retrieval-metrics.md#275-hybrid-search-with-rrf-cross-encoder-reranking-and-an-evaluation)
- [ ] [2.7.6 Answer with citations (Anthropic SDK)](../02-rag-and-retrieval-metrics.md#276-answer-with-citations-anthropic-sdk)
- [ ] [2.7.7 The same pipeline in Postgres with pgvector](../02-rag-and-retrieval-metrics.md#277-the-same-pipeline-in-postgres-with-pgvector)
- [ ] [2.7.8 Heading-aware chunking vs fixed-size chunking](../02-rag-and-retrieval-metrics.md#278-heading-aware-chunking-vs-fixed-size-chunking)
- [ ] Run `pytest -q` in `code/02_rag`
- [ ] [Exercise 1](../02-rag-and-retrieval-metrics.md#exercises): By hand: fuse two rankings
- [ ] [Exercise 2](../02-rag-and-retrieval-metrics.md#exercises): Change a script: does the first stage matter if you rerank?

## 5. Questions

Answer aloud before you open each one, and mark it ✓, partly or ✗. **★** marks a checkpoint question; do these first, then the ones marked **new**. If you run out of time, leave the rest for revision.

**[Design and fundamentals](../02-rag-and-retrieval-metrics.md#design-and-fundamentals)**

- [ ] Q1. What is RAG, and why use it instead of putting the knowledge into the model?
- [ ] Q2. Walk me through building a RAG system over 10,000 internal PDFs. ★
- [ ] Q3. How do you choose chunk size and overlap?
- [ ] Q4. How do you choose an embedding model?
- [ ] Q5. Cosine similarity, dot product, Euclidean distance: when do they give the same ranking?

**[Retrieval](../02-rag-and-retrieval-metrics.md#retrieval)**

- [ ] Q6. How does HNSW work, and what do its parameters do?
- [ ] Q7. Flat vs IVF vs HNSW vs PQ: how do you choose an index?
- [ ] Q8. Why use hybrid search, and how do you combine the two result lists? ★
- [ ] Q9. Bi-encoder vs cross-encoder: why does retrieval use two stages?
- [ ] Q10. What are query rewriting, multi-query and HyDE?
- [ ] Q11. How do metadata filters interact with vector search?
- [ ] Q12. What are contextual retrieval and parent document retrieval?

**[Evaluation and debugging](../02-rag-and-retrieval-metrics.md#evaluation-and-debugging)**

- [ ] Q13. Recall@K, Precision@K, MRR, nDCG: what does each measure, and which matters most for RAG?
- [ ] Q14. Compute Recall@3, Precision@3, RR and nDCG@5 for the ranking X, A, Y, B, Z, where A has grade 2 and B grade 1. ★
- [ ] Q15. The right document is in the vector database, but the RAG answer is wrong. Where do you start? ★
- [ ] Q16. How do you evaluate a RAG system end to end?
- [ ] Q17. How do you make a RAG system cite sources and avoid answering beyond them?

**[Advanced and production](../02-rag-and-retrieval-metrics.md#advanced-and-production)**

- [ ] Q18. Context windows hold a million tokens now. Why still use RAG?
- [ ] Q19. When are agentic RAG and GraphRAG worth their cost?
- [ ] Q20. How do you keep a RAG index up to date and secure?
- [ ] Q21. Where does latency go in a RAG request, and how do you reduce it?
- [ ] Q22. How do you handle PDFs with tables, charts and scanned pages?

**[Building the eval set and tuning models](../02-rag-and-retrieval-metrics.md#building-the-eval-set-and-tuning-models)**

- [ ] Q23. You have no labelled queries. How do you build a retrieval eval set, and how many queries do you need? **new**
- [ ] Q24. When would you fine-tune an embedding model or a reranker? **new**

## 6. Revision and case study

- [ ] Answer again last week's questions marked partly or ✗ (30 min)
- [ ] Read the case study [Notion: cheaper vector search](../case-studies.md#notion-cheaper-vector-search)
- [ ] Say its 60-second answer aloud without reading

## 7. Build project

- [ ] [Chat with your PDFs, with citations](../02-rag-and-retrieval-metrics.md#28-build-project). Build the smallest version that works and measure one thing

## 8. Close the week

- [ ] [Exercise 3](../02-rag-and-retrieval-metrics.md#exercises), aloud in 15 minutes: Design: an HR policy assistant
- [ ] The [check questions](../02-rag-and-retrieval-metrics.md#how-to-check-understanding), aloud
- [ ] Add anything you couldn't answer to your revision list

## If you only have three hours

Watch the first video, read [2.2 Key concepts](../02-rag-and-retrieval-metrics.md#22-key-concepts) and [the hardest idea](../02-rag-and-retrieval-metrics.md#the-hardest-idea-explained), then answer Q2, Q8, Q14, Q15 and the check questions.

---

[← Week 1](01-llm-basics.md) · [All study guides](README.md) · [Week 3 →](03-ai-agents-memory-and-mcp.md)
