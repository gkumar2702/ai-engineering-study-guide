# YouTube text

**Title:** RAG Explained: Chunking, Vector Search, Reranking and Evaluation, Step by Step

**Description:**

The right article was in the database, and the assistant still gave a wrong answer. Where do you look first? And why can a search by meaning rank the right article fourth when the customer typed its exact error code? This lesson answers both. It builds a retrieval-augmented generation (RAG) system step by step: parsing, chunking, embeddings, HNSW, BM25, rank fusion and reranking. It then covers how to measure the search, write answers with citations, and handle permissions, updates, latency and cost.

You need the basics from lesson 1: tokens, embeddings and the context window.

Lesson 2 of 12. All lessons in order: https://www.youtube.com/playlist?list=PLIggSWRWr4Yc
Study guide with notes, code and tests: https://github.com/gkumar2702/ai-engineering-study-guide

Chapters:
0:00 What RAG does
2:39 Parsing and chunking
6:57 Embeddings and vector search
11:45 Keyword search with BM25
14:44 Hybrid search and reranking
19:06 Measuring retrieval
23:09 Writing the answer
26:33 Running RAG in production
30:40 Common mistakes and recap

The search and reranking scores are real output from all-MiniLM-L6-v2 and ms-marco-MiniLM-L6-v2 (both Apache 2.0) on a small set of 13 articles and 6 questions. They are an illustration, not a benchmark. The answers and refusals in chapter 7 are real replies from Qwen2.5-1.5B-Instruct (Apache 2.0) to 20 questions, labelled by hand. Slides marked "example", "simulated" or "calculated" are not measurements. Laptop timings are from one computer with short texts. Claude prices and API behaviour were checked on 26 December 2026 and may change.

Sources:
Retrieval-augmented generation: https://arxiv.org/abs/2005.11401
Contextual Retrieval, Anthropic: https://www.anthropic.com/engineering/contextual-retrieval
HNSW: https://arxiv.org/abs/1603.09320
FAISS: https://github.com/facebookresearch/faiss
pgvector: https://github.com/pgvector/pgvector
MTEB: https://arxiv.org/abs/2210.07316
Reciprocal rank fusion: https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf
Sentence-BERT (bi-encoders): https://arxiv.org/abs/1908.10084
Embedding model: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
Reranker: https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2
Answer model: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
Labels for queries and passages (E5): https://huggingface.co/intfloat/e5-base-v2
Lost in the Middle: https://arxiv.org/abs/2307.03172
GraphRAG: https://arxiv.org/abs/2404.16130
Two years of vector search at Notion: https://www.notion.com/blog/two-years-of-vector-search-at-notion
Claude citations: https://platform.claude.com/docs/en/build-with-claude/citations
Claude pricing: https://platform.claude.com/docs/en/about-claude/pricing

The narration is computer-generated (Kokoro).

**Tags:** RAG, retrieval augmented generation, AI engineering, embeddings, vector search, HNSW, BM25, hybrid search, reranking, chunking, nDCG, recall, pgvector, LLM
