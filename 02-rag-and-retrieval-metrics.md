# 2. RAG and retrieval metrics

Retrieval-augmented generation (RAG) fetches relevant text at request time and puts it in the prompt, so the model answers from your documents instead of from memory. Most RAG failures are retrieval failures, so interviews focus on chunking, hybrid search, reranking and the metrics that show whether the right chunk was found.

**[Study guide for this topic](study-guides/02-rag-and-retrieval-metrics.md)** · [← Back to contents](README.md) · Previous: [← 1. LLM basics](01-llm-basics.md) · Next: [3. AI agents, memory and MCP →](03-ai-agents-memory-and-mcp.md)

## Contents

- [2.1 The RAG pipeline](#21-the-rag-pipeline)
- [2.2 Key concepts](#22-key-concepts)
- [2.3 Core formulas](#23-core-formulas)
- [2.4 Retrieval metrics, worked by hand](#24-retrieval-metrics-worked-by-hand)
- [2.5 Read and watch](#25-read-and-watch)
  - [Videos](#videos)
  - [MOOCs (full online courses)](#moocs-full-online-courses)
  - [Courses, repositories and interactive tools](#courses-repositories-and-interactive-tools)
  - [Practice questions online](#practice-questions-online)
- [2.6 Interview Q&A](#26-interview-qa)
  - [Design and fundamentals](#design-and-fundamentals) (Q1–Q5)
  - [Retrieval](#retrieval) (Q6–Q12)
  - [Evaluation and debugging](#evaluation-and-debugging) (Q13–Q17)
  - [Advanced and production](#advanced-and-production) (Q18–Q22)
  - [Building the eval set and tuning models](#building-the-eval-set-and-tuning-models) (Q23–Q24)
- [2.7 Code](#27-code)
- [2.8 Build project](#28-build-project)
- [Teaching notes](#teaching-notes)

---

## 2.1 The RAG pipeline

```mermaid
flowchart LR
    subgraph Indexing [Indexing, offline]
        A[Documents] --> B[Parse<br/>PDF, HTML, tables] --> C[Chunk] --> D[Embed]
        D --> E[(Vector index<br/>HNSW)]
        C --> F[(Keyword index<br/>BM25)]
    end
    subgraph Query [Query time]
        Q[User question] --> R[Rewrite query]
        R --> S1[Dense search]
        R --> S2[BM25 search]
        S1 --> T[Fuse with RRF<br/>+ metadata filters]
        S2 --> T
        T --> U[Rerank top 20-50<br/>cross-encoder]
        U --> V[Top 3-8 chunks<br/>into the prompt]
        V --> W[LLM answer<br/>with citations]
    end
    E -.-> S1
    F -.-> S2
```

**Indexing (offline)**

1. **Parse** each document into clean text, keeping structure: headings, tables, page numbers.
2. **Chunk** the text into passages of a few hundred tokens, with some overlap or along section boundaries.
3. **Embed** each chunk with an embedding model and store the vector with metadata (source, date, access group).
4. **Index** the vectors in an approximate nearest-neighbour index (HNSW) and the text in a keyword index (BM25).

**Query time**

1. **Rewrite** the question if needed: resolve "it" from chat history, expand acronyms, split multi-part questions.
2. **Retrieve** candidates from both indexes, applying metadata filters (tenant, date, permissions).
3. **Fuse** the two ranked lists with reciprocal rank fusion.
4. **Rerank** the top 20 to 50 candidates with a cross-encoder and keep the best 3 to 8.
5. **Generate** an answer from those chunks only, with citations, and a fixed reply when the chunks don't contain the answer.
6. **Evaluate** retrieval (Recall@K, MRR, nDCG) and generation (faithfulness, answer relevance) separately (topic 4).

## 2.2 Key concepts

| Concept | What it is | What interviewers check |
| --- | --- | --- |
| Chunking | Splitting documents into retrievable passages: fixed-size, sentence- or paragraph-based, recursive (by headings, then paragraphs, then sentences), or semantic (split where meaning changes) | Trade-off: small chunks match precisely but lose context; large chunks carry context but dilute the embedding |
| Chunk overlap | Repeating the end of one chunk at the start of the next (typically 10–20%) | A fact split across a boundary stays retrievable; costs index size |
| Embedding model | A model that maps text to a dense vector (all-MiniLM-L6-v2: 384 dimensions) | How to choose one: MTEB retrieval scores, domain, language, dimensions, cost, max input length |
| Cosine similarity | The cosine of the angle between two vectors, from −1 to 1 | Equal to dot product on normalized vectors; ranking by Euclidean distance is then the same too. The raw score is not a calibrated relevance probability: compare ranks, not scores, across queries |
| Vector database | Stores vectors plus metadata and runs approximate nearest-neighbour search (FAISS, Chroma, Qdrant, Pinecone, Weaviate, pgvector) | When pgvector in your existing Postgres is enough vs a dedicated service |
| ANN, HNSW | Approximate nearest-neighbour search. HNSW builds a layered graph and searches it greedily from the top layer down. | Parameters M, efConstruction, efSearch; recall vs latency vs memory |
| IVF, PQ | IVF clusters vectors with k-means and searches only the nearest clusters (nprobe). PQ compresses each vector into short codes. | When memory matters more than recall: billions of vectors |
| BM25 | Keyword ranking from term frequency, inverse document frequency and length normalization | Exact matches on IDs, error codes, names and rare terms that embeddings blur |
| Hybrid search | Run dense and keyword search and merge the results | How to merge: reciprocal rank fusion (RRF) vs weighted score blending |
| Reciprocal rank fusion | score(d) = Σ 1 / (k + rank), usually k = 60 | Uses ranks only, so scores on different scales need no calibration |
| Bi-encoder vs cross-encoder | A bi-encoder embeds query and document separately (fast, precomputed); a cross-encoder reads them together and outputs one relevance score (slow, more accurate) | Why retrieval is two-stage: recall first, precision second |
| Query rewriting, multi-query | Use an LLM to rewrite the question, or generate several versions and merge their results | Follow-up questions in chat ("what about the second one?") need rewriting |
| HyDE | Generate a hypothetical answer and search with its embedding | Answers look more like documents than questions do; risk when the guess is wrong |
| Metadata filters | Restrict search by fields such as tenant, date, product or permission group | Pre-filter vs post-filter; filtered HNSW can return too few results |
| Citations | The answer points to the chunk ids it used | Lets users and evaluators check claims; enables faithfulness metrics |
| Contextual retrieval | Before indexing, prepend to each chunk a short LLM-written note placing it in its document | Anthropic (Sep 2024) reported 49% fewer failed top-20 retrievals with contextual embeddings plus contextual BM25, 67% with reranking added |
| Parent document retrieval | Search small chunks, then return their larger parent section to the LLM ("small to big") | Precise matching plus enough context to answer |
| Agentic RAG | An agent decides whether to search, which tool or index to use, and whether to search again | More accurate on multi-hop questions; slower and harder to evaluate |
| GraphRAG | Extract entities and relations into a graph, summarize communities, answer from the summaries | Questions about the whole corpus ("main themes") that chunk search can't answer; costly indexing |
| pgvector | Vector type and HNSW/IVFFlat indexes inside Postgres | Joins, filters and transactions with your existing data |
| Document parsing | Turning PDFs, slides and scans into text while keeping tables and layout | Most real-world quality problems start here |
| Long context vs RAG | Put everything in a long context window, or retrieve | Cost per request, latency, lost in the middle, corpus size, freshness, access control |

## 2.3 Core formulas

Cosine similarity:

```math
\cos(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\lVert \mathbf{q} \rVert \, \lVert \mathbf{d} \rVert}
```

BM25 score of document D for query terms q_i. f = term frequency in D, |D| = document length, avgdl = average document length; usually k1 = 1.2 to 2.0 and b = 0.75.

```math
\text{BM25}(D, Q) = \sum_{i} \text{IDF}(q_i) \cdot \frac{f(q_i, D)\,(k_1 + 1)}{f(q_i, D) + k_1 \left(1 - b + b \frac{|D|}{\text{avgdl}}\right)}
\qquad
\text{IDF}(q_i) = \ln\left(1 + \frac{N - n(q_i) + 0.5}{n(q_i) + 0.5}\right)
```

Reciprocal rank fusion over rankings r (k = 60 in the original paper):

```math
\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}
```

Retrieval metrics for one query (average over queries for the final score; MRR is the mean of the reciprocal rank):

```math
\text{Recall@}K = \frac{|\text{relevant} \cap \text{top}K|}{|\text{relevant}|}
\qquad
\text{Precision@}K = \frac{|\text{relevant} \cap \text{top}K|}{K}
\qquad
\text{RR} = \frac{1}{\text{rank of first relevant}}
```

```math
\text{DCG@}K = \sum_{i=1}^{K} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}
\qquad
\text{nDCG@}K = \frac{\text{DCG@}K}{\text{IDCG@}K}
```

## 2.4 Retrieval metrics, worked by hand

A practice question from the topic list: match each metric to its definition, then compute them.

| Metric | Definition | Use it when |
| --- | --- | --- |
| Recall@K | Fraction of the relevant docs found in the top K | You pass K chunks to the LLM and need the answer to be among them. The main RAG retrieval metric. |
| Precision@K | Fraction of the top K that is relevant | Irrelevant chunks cost tokens or distract the model |
| MRR | Average of 1 / rank of the first relevant doc | One right answer per query and you care how high it appears (FAQ lookup) |
| nDCG | Graded relevance, discounted by rank position | Some docs are more relevant than others and order matters (search results, reranker evaluation) |

**Example.** The system returns `X, A, Y, B, Z`. The relevant documents are A (grade 2, answers the question) and B (grade 1, partly relevant).

- **Recall@3** = relevant in top 3 / all relevant = {A} / {A, B} = 1/2 = **0.5**
- **Precision@3** = relevant in top 3 / 3 = 1/3 = **0.333**
- **Reciprocal rank** = first relevant is A at rank 2 = 1/2 = **0.5**
- **DCG@5** = (2² − 1)/log₂3 + (2¹ − 1)/log₂5 = 3/1.585 + 1/2.322 = 1.893 + 0.431 = **2.323**
- **IDCG@5** (best order: A, then B) = 3/log₂2 + 1/log₂3 = 3 + 0.631 = **3.631**
- **nDCG@5** = 2.323 / 3.631 = **0.640**

[`metrics.py`](code/02_rag/metrics.py) prints the same numbers.

## 2.5 Read and watch

| Source | What you get from it |
| --- | --- |
| [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (Lewis et al., 2020) | The paper that named RAG |
| [Anthropic: Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (Sep 2024) | Contextual embeddings, contextual BM25 and reranking, with measured gains |
| [Pinecone: Chunking strategies](https://www.pinecone.io/learn/chunking-strategies/) | Fixed, recursive, document-structure and semantic chunking compared |
| [HNSW paper](https://arxiv.org/abs/1603.09320) (Malkov and Yashunin) | The graph index behind most vector databases |
| [Pinecone: HNSW explained](https://www.pinecone.io/learn/series/faiss/hnsw/) | A readable walk-through of HNSW layers and parameters, with FAISS code |
| [FAISS wiki](https://github.com/facebookresearch/faiss/wiki) | Index types (Flat, IVF, PQ, HNSW) and how to pick one |
| [Okapi BM25 (Wikipedia)](https://en.wikipedia.org/wiki/Okapi_BM25) and [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf) (Robertson and Zaragoza) | The BM25 formula, then its derivation |
| [Reciprocal Rank Fusion](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf) (Cormack et al., 2009) | The two-page paper behind RRF and k = 60 |
| [Sentence-Transformers: cross-encoders](https://www.sbert.net/examples/cross_encoder/applications/README.html) | Bi-encoder vs cross-encoder and retrieve-then-rerank |
| [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard) | Compare embedding models on retrieval tasks |
| [HyDE](https://arxiv.org/abs/2212.10496) (Gao et al., 2022) | Searching with a hypothetical answer |
| [ColBERT](https://arxiv.org/abs/2004.12832) | Late interaction: per-token embeddings, between bi- and cross-encoders |
| [GraphRAG](https://arxiv.org/abs/2404.16130) (Microsoft, 2024) | Entity graphs and community summaries for corpus-wide questions |
| [RAPTOR](https://arxiv.org/abs/2401.18059) | A tree of recursive summaries for retrieval at several levels of detail |
| [Self-RAG](https://arxiv.org/abs/2310.11511) | A model that decides when to retrieve and critiques its own output |
| [LangChain: ParentDocumentRetriever](https://reference.langchain.com/python/langchain-classic/retrievers/parent_document_retriever/ParentDocumentRetriever) | Small-to-big retrieval: search small chunks, return their parent documents. In LangChain 1.x it lives in the `langchain-classic` package. |
| [pgvector README](https://github.com/pgvector/pgvector#hnsw) and [hybrid search example](https://github.com/pgvector/pgvector-python/blob/master/examples/hybrid_search/rrf.py) | HNSW and IVFFlat in Postgres, filtering and iterative scans (on by default for HNSW since 1.0.0, released 8 Dec 2026); the RRF query that [2.7.7](#277-the-same-pipeline-in-postgres-with-pgvector) follows |
| [Docling](https://github.com/docling-project/docling) | Open-source parsing of PDFs, tables and layouts |
| [RAGAS paper](https://arxiv.org/abs/2309.15217) and [RAGAS metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/) | Faithfulness, answer relevance (now called response relevancy in RAGAS), context precision and recall |
| [Claude docs: Citations](https://platform.claude.com/docs/en/build-with-claude/citations) | Built-in citations that point to exact passages in supplied documents |
| [Discounted cumulative gain (Wikipedia)](https://en.wikipedia.org/wiki/Discounted_cumulative_gain) | DCG and nDCG with worked examples |

Everything below is free to use. Lengths and upload dates come from YouTube; repositories were checked on GitHub (stars, last update, not archived) on 20 Dec 2026.

### Videos

| Video | Length | What it covers |
| --- | --- | --- |
| [IBM Technology: What is Retrieval-Augmented Generation (RAG)?](https://www.youtube.com/watch?v=T-D1OfcDW1M) (2023) | 7 min | Why retrieval reduces outdated and unsupported answers. Watch this first. |
| [IBM Technology: What is a Vector Database?](https://www.youtube.com/watch?v=t9IDoenf-lo) (2024) | 8 min | Embeddings, similarity search and approximate indexes |
| [Fireship: Vector databases are so hot right now. WTF are they?](https://www.youtube.com/watch?v=klTvEwg3oJ4) (2023) | 3 min | The same idea in three minutes |
| [IBM Technology: RAG vs Fine-Tuning vs Prompt Engineering](https://www.youtube.com/watch?v=zYGDpG-pTho) (2025) | 13 min | When to use each, which topic 9 covers in depth |
| [LangChain: RAG From Scratch](https://www.youtube.com/playlist?list=PLfaIDFEXuae2LXbO1_PKyVJiQ23ZztA0x) (playlist) and the [2 h 33 min single video](https://www.youtube.com/watch?v=sVcwVQRHIc8) (freeCodeCamp, 2024) | 2 h 33 min | Indexing, multi-query, RAG-Fusion, decomposition, HyDE, routing, multi-representation indexing, RAPTOR, ColBERT, CRAG and Self-RAG, each in a short notebook ([2.2](#22-key-concepts)) |
| [Stanford CS25: Retrieval Augmented Language Models](https://www.youtube.com/watch?v=mE7IDf2SmJg) (Douwe Kiela, 2024) | 1 h 19 min | A co-author of the original RAG paper introduces retrieval augmentation, surveys the research and lists open questions |
| [Jerry Liu: Building Production-Ready RAG Applications](https://www.youtube.com/watch?v=TRjq7t2Ms5I) (2023) | 19 min | Common failure modes of a basic RAG pipeline and techniques to fix them, from the creator of LlamaIndex |
| [Daniel Bourke: Local RAG from scratch](https://www.youtube.com/watch?v=qN_2fnOPY-M) (2024) | 5 h 41 min | A complete RAG pipeline over a PDF textbook without frameworks: chunking, embedding, search, prompting a local model |

### MOOCs (full online courses)

Full courses with a syllabus and a sequence of lectures, from universities and course platforms. The lectures and materials are free unless the row says otherwise. Checked on 20 Dec 2026.

| Course | Format and cost | What it covers |
| --- | --- | --- |
| [DataTalksClub: LLM Zoomcamp](https://github.com/DataTalksClub/llm-zoomcamp) | Free: pre-recorded videos, homework and a project. Self-paced at any time; the certificate needs a live cohort (the [2026 cohort](https://datatalks.club/courses/llm-zoomcamp/2026) ran June to September and is closed) | Seven modules: agentic RAG, vector search, orchestration, evaluation, monitoring, best practices and an end-to-end project. The closest course to this topic's build project |
| [DeepLearning.AI: Retrieval Augmented Generation (RAG)](https://www.coursera.org/learn/retrieval-augmented-generation-rag) | Coursera. Not free by default: enrolling starts a free trial or needs Coursera Plus. Some courses also offer "Full Course, No Certificate" on the enrol page, so check there first. 5 modules, about 3 weeks at 10 hours a week | Labs build a RAG system step by step: semantic search, BM25 and reciprocal rank fusion compared ([2.3](#23-core-formulas)), chunking and indexing in Weaviate, a domain chatbot, then monitoring and logging |
| [Kaggle and Google: 5-Day Gen AI Intensive](https://www.kaggle.com/learn-guide/5-day-genai) | Free and self-paced; needs a Kaggle account. Whitepapers, codelabs and livestream recordings | Use the embeddings and vector stores day: how embeddings are trained, vector search algorithms and vector databases |

### Courses, repositories and interactive tools

| Resource | What you get from it |
| --- | --- |
| [langchain-ai/rag-from-scratch](https://github.com/langchain-ai/rag-from-scratch) | The notebooks for the RAG From Scratch videos |
| [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) | One notebook per technique: chunking variants, query transformations, reranking, fusion, contextual headers, graph RAG, evaluation |
| [Hugging Face cookbook: Advanced RAG](https://huggingface.co/learn/cookbook/advanced_rag) | Building and evaluating a RAG system over the Hugging Face docs with open models, including chunk-size and reranking choices |
| [Pinecone: What is a vector database?](https://www.pinecone.io/learn/vector-database/) and [Weaviate: Hybrid search explained](https://weaviate.io/blog/hybrid-search-explained) | How vector indexes work, and how BM25 and vector scores are fused ([2.3](#23-core-formulas)) |
| [Jason Liu: Systematically improving your RAG](https://jxnl.co/writing/2024/05/22/systematically-improving-your-rag/) | A method for improving RAG with synthetic questions, retrieval metrics and query segmentation |
| [Eugene Yan: Patterns for building LLM-based systems and products](https://eugeneyan.com/writing/llm-patterns/) | Retrieval, evals, caching and guardrails as patterns, with references |
| [Cohere LLM University](https://cohere.com/llmu) | Free lessons on embeddings, semantic search, reranking and RAG |
| [RAGAS](https://github.com/vibrantlabsai/ragas) and [microsoft/graphrag](https://github.com/microsoft/graphrag) | The evaluation library and the GraphRAG implementation from [2.5](#25-read-and-watch) (RAGAS moved to this organisation) |

### Practice questions online

Answer each question out loud before reading the answer, then compare it with [2.6](#26-interview-qa).

| Source | Questions for this topic | Answers |
| --- | --- | --- |
| [KalyanKS-NLP: RAG Interview Questions and Answers Hub](https://github.com/KalyanKS-NLP/RAG-Interview-Questions-and-Answers-Hub) | 100+ questions on chunking, retrieval, query transformation (HyDE, HyPE), reranking, hyperparameters, evaluation | In the repository |
| [AI Engineer Interview Questions: RAG and retrieval](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/04-rag-and-retrieval) | A crash course followed by 63 questions | In the repository |
| [AI Engineer Interview Questions: coding challenges](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/12-coding-challenges) | Implement it yourself in NumPy, then run the tests: semantic search for RAG, text chunking, hybrid search and reranking, eval metrics | A reference solution and tests in each file |
| [Awesome Generative AI Guide: 62 common GenAI questions](https://github.com/aishwaryanr/awesome-generative-ai-guide/blob/main/interview_prep/60_gen_ai_questions.md) | The "Embeddings" section (14 questions) | In the file |
| [AI Engineering Interview Questions (Amit Shekhar): RAG](https://github.com/amitshekhariitbhu/ai-engineering-interview-questions#retrieval-augmented-generation-rag) and [vector databases and embeddings](https://github.com/amitshekhariitbhu/ai-engineering-interview-questions#vector-databases-and-embeddings) | 43 and 29 questions (counted 20 Dec 2026) | 29 of 43 and 20 of 29 link to an answer on the author's blog or YouTube channel; the rest have no answer |
| [LLMInterviewQuestions: RAG](https://github.com/llmgenai/LLMInterviewQuestions#retrieval-augmented-generation-rag), [embedding models](https://github.com/llmgenai/LLMInterviewQuestions#embedding-models), [vector databases](https://github.com/llmgenai/LLMInterviewQuestions#internal-working-of-vector-databases), [advanced search](https://github.com/llmgenai/LLMInterviewQuestions#advanced-search-algorithms) | Question lists collected from interviews | Questions only; the answers are in a paid course |

## 2.6 Interview Q&A

Answer each question out loud before opening it.

### Design and fundamentals

<details>
<summary><b>Q1. What is RAG, and why use it instead of putting the knowledge into the model?</b></summary>

RAG retrieves relevant passages at request time and adds them to the prompt, so the model answers from supplied text. Compared with fine-tuning the knowledge in: updates are immediate (re-index a document instead of retraining); answers can cite sources, which users and auditors can check; access control can be applied per user at retrieval time; and it reduces hallucination on facts the model never saw. Fine-tuning is better for changing behaviour, style or format, and the two combine well (topic 9).

</details>

<details>
<summary><b>Q2. Walk me through building a RAG system over 10,000 internal PDFs.</b></summary>

1. **Parsing:** extract text with layout, tables and page numbers (Docling or a commercial parser); OCR scans; store document metadata (title, owner, date, access group).
2. **Chunking:** split by headings, then paragraphs, to about 300–800 tokens with 10–20% overlap; add the document title and section path to each chunk (contextual retrieval).
3. **Indexing:** embed with a model chosen on MTEB retrieval scores and tested on your own queries; HNSW index plus BM25; pgvector is enough at this scale (a few million chunks at most).
4. **Query:** rewrite follow-up questions, run hybrid search with permission filters, fuse with RRF, rerank the top 50 with a cross-encoder, keep the top 5.
5. **Generation:** a prompt that allows only the given sources, requires citations and has a fixed "not found" reply.
6. **Evaluation:** 100–200 real questions with labelled relevant chunks; track Recall@5 and MRR for retrieval and faithfulness for answers; run them in CI.
7. **Operations:** re-index on document change, delete chunks of removed documents, log queries and retrieved chunks, collect thumbs up/down.

</details>

<details>
<summary><b>Q3. How do you choose chunk size and overlap?</b></summary>

Start from the content and the questions. Short factual questions over FAQs favour small chunks (100–300 tokens); questions that need explanation over long reports favour larger chunks (500–1,000 tokens) or small chunks that return their parent section. Split along structure (headings, paragraphs) rather than at fixed character counts, so a chunk covers one idea. Use 10–20% overlap so facts at a boundary survive. A common starting point for long documents is 400–800 tokens with about 15% overlap, split at headings, with the heading path ("Billing > Refunds") at the start of each chunk so a chunk still says what it is about when read alone ([2.7.8](#278-heading-aware-chunking-vs-fixed-size-chunking)). Check the embedding model's input limit first: many tools silently drop the text after it (all-MiniLM-L6-v2 reads 256 tokens). Then measure: build the eval set first, label the answer text rather than chunk IDs (the IDs change with the chunk size), and try 2–3 chunk sizes. Compare them at the same total number of tokens in the prompt, not at the same K: five 800-token chunks send four times as much text as five 200-token chunks, so Recall@5 favours the larger size. For a 4,000-token budget, compare Recall@20 at 200 tokens with Recall@5 at 800, and pick the size that finds the answer most often. See [`chunking.py`](code/02_rag/chunking.py).

</details>

<details>
<summary><b>Q4. How do you choose an embedding model?</b></summary>

Shortlist from the retrieval tab of the MTEB leaderboard, then filter by: language and domain coverage (code, legal, medical, multilingual); maximum input length (must exceed your chunk size); dimensions (higher costs more storage and search time; some models allow truncating dimensions, called Matryoshka embeddings); hosted API vs self-hosted (data residency, cost per million tokens); and latency. Then test the top 2–3 on your own labelled queries, because leaderboard rank often does not carry over to a specific domain. Changing the model later means re-embedding the whole corpus, so version the index.

</details>

<details>
<summary><b>Q5. Cosine similarity, dot product, Euclidean distance: when do they give the same ranking?</b></summary>

When vectors are normalized to length 1. Then cosine similarity equals the dot product, and squared Euclidean distance equals 2 − 2 × cosine, so all three rank documents identically. That is why most pipelines normalize embeddings and use inner-product indexes (faster). If vectors are not normalized, the dot product also rewards vector length, which some models are trained to use; follow the model card's recommended metric.

</details>

### Retrieval

<details>
<summary><b>Q6. How does HNSW work, and what do its parameters do?</b></summary>

HNSW (hierarchical navigable small world) builds a graph in layers: every vector is in the bottom layer, and a random, shrinking subset is also in each higher layer. A search starts at the top layer, greedily moves to the neighbour closest to the query, drops a layer, and repeats until the bottom layer, where it keeps a candidate list of size efSearch. Search time grows roughly logarithmically with the number of vectors. Parameters: **M**, the links per node (higher means better recall and more memory); **efConstruction**, the candidate list size while building (higher means a better graph and a slower build); **efSearch**, the candidate list size at query time (higher means better recall and slower queries, and it can be tuned per query). See [`dense_hnsw.py`](code/02_rag/dense_hnsw.py).

</details>

<details>
<summary><b>Q7. Flat vs IVF vs HNSW vs PQ: how do you choose an index?</b></summary>

**Flat** (brute force) is exact and fine up to roughly a few hundred thousand vectors, and it is the baseline for measuring recall. **HNSW** gives high recall at low latency and is the usual default, but it holds full vectors plus graph links in memory. **IVF** clusters vectors with k-means and searches the nprobe nearest clusters; it builds faster and uses less memory than HNSW, with lower recall at the same speed. **PQ** (product quantization) compresses vectors: a 768-dimension float32 vector (3,072 bytes) can become 96 bytes, 32 times smaller, at some loss of accuracy. At billions of vectors, IVF + PQ (often with a reranking pass on full vectors) is the common choice.

</details>

<details>
<summary><b>Q8. Why use hybrid search, and how do you combine the two result lists?</b></summary>

Dense search matches meaning ("parcel came broken" finds "arrives damaged"), but it blurs exact tokens: in the code for this topic, the query "what does E1042 mean" scores 0.512 against the E1042 document and 0.511 against E1043. BM25 matches exact terms (IDs, error codes, product names, rare words) but misses paraphrases. Running both and merging covers both kinds of query. Merge with reciprocal rank fusion, which adds 1/(60 + rank) from each list and needs no score calibration. The alternative is a weighted sum of normalized scores, which needs tuning. In [`hybrid_eval.py`](code/02_rag/hybrid_eval.py), RRF raised Recall@3 from 0.750 (dense only) to 0.917.

</details>

<details>
<summary><b>Q9. Bi-encoder vs cross-encoder: why does retrieval use two stages?</b></summary>

A bi-encoder embeds the query and each document separately, so document vectors are computed once and search over millions takes milliseconds, but query and document never interact inside the model. A cross-encoder takes the query and one document together and outputs a relevance score; attention between their tokens makes it more accurate, but it must run once per candidate at query time. So: stage 1 uses bi-encoder plus BM25 for recall (top 50–100), stage 2 uses the cross-encoder for precision (top 5). In the code for this topic, reranking raised MRR from 0.917 to 1.000. Hosted rerankers (Cohere, Voyage) and LLM-based reranking are alternatives.

</details>

<details>
<summary><b>Q10. What are query rewriting, multi-query and HyDE?</b></summary>

**Query rewriting:** an LLM turns the raw input into a standalone search query, which is essential in chat ("what about the second plan?" becomes "pricing of the Pro plan"). **Multi-query:** generate 3–5 phrasings, search with each, and fuse the results with RRF; this improves recall for vague questions. **HyDE:** ask the LLM for a hypothetical answer and search with its embedding, because an answer looks more like the stored documents than a question does. All three add an LLM call (latency and cost), and HyDE can mislead retrieval when the guessed answer is wrong. Use them when evals show recall problems.

</details>

<details>
<summary><b>Q11. How do metadata filters interact with vector search?</b></summary>

**Post-filtering** searches first and then drops results that fail the filter; with a selective filter (one tenant out of thousands) you can end up with zero results. **Pre-filtering** restricts the candidate set first, which is correct but can make HNSW traversal slow or incomplete. Vector databases handle this with filtered HNSW traversal, payload indexes, or by partitioning (one collection or partition per tenant). In pgvector, iterative index scans keep scanning until enough rows pass the filter; pgvector 1.0 turns them on by default for HNSW, and earlier versions need `SET hnsw.iterative_scan`. For access control, always filter inside the retrieval query, never after generation.

</details>

<details>
<summary><b>Q12. What are contextual retrieval and parent document retrieval?</b></summary>

**Contextual retrieval** (Anthropic): before indexing, an LLM writes one or two sentences placing each chunk in its document ("This chunk is from ACME's Q2 2023 10-Q; revenue grew 3% over the previous quarter") and that text is prepended before embedding and BM25 indexing. A chunk that says only "revenue grew 3%" then becomes findable. Anthropic reported (Sep 2024) that the top-20 retrieval failure rate fell from 5.7% to 2.9% (49% fewer failures) with contextual embeddings plus contextual BM25, and to 1.9% (67%) with reranking added. Prompt caching keeps the cost of generating the notes low: they estimated $1.02 per million document tokens, once. **Parent document retrieval** indexes small chunks for precise matching but returns their parent section (or neighbouring chunks) to the LLM, so the answer has enough context.

</details>

### Evaluation and debugging

<details>
<summary><b>Q13. Recall@K, Precision@K, MRR, nDCG: what does each measure, and which matters most for RAG?</b></summary>

Recall@K: the fraction of relevant documents that appear in the top K. Precision@K: the fraction of the top K that is relevant. MRR: the mean over queries of 1/rank of the first relevant document. nDCG: graded relevance with a log discount by position, normalized by the best possible order. For RAG, Recall@K at the K you actually pass to the LLM matters most, because the model cannot use a chunk it never sees. MRR and nDCG matter when order matters: a small K, or lost-in-the-middle effects. Precision matters when extra chunks cost tokens or distract the model. Worked example: [2.4](#24-retrieval-metrics-worked-by-hand).

</details>

<details>
<summary><b>Q14. Compute Recall@3, Precision@3, RR and nDCG@5 for the ranking X, A, Y, B, Z, where A has grade 2 and B grade 1.</b></summary>

Recall@3 = 1/2 = 0.5. Precision@3 = 1/3 = 0.333. RR = 1/2 = 0.5. DCG@5 = 3/log₂3 + 1/log₂5 = 2.323; IDCG@5 = 3/1 + 1/log₂3 = 3.631; nDCG@5 = 0.640. The steps are in [2.4](#24-retrieval-metrics-worked-by-hand).

</details>

<details>
<summary><b>Q15. The right document is in the vector database, but the RAG answer is wrong. Where do you start?</b></summary>

Find which stage failed, in pipeline order, using logged traces:

1. **Retrieval:** is the right chunk in the top K? If not, check parsing (was the text extracted, are tables garbled?), chunking (is the fact split across chunks?), the embedding (try BM25: is it an exact-term query?), filters (was it excluded by metadata?) and query rewriting.
2. **Ranking and context:** is it retrieved but ranked low, cut by the top-K limit, or buried in the middle of a long context? Add or tune a reranker; put the best chunks first.
3. **Generation:** is it in the context but the answer ignores or contradicts it? Check the prompt (does it require using only the sources?), conflicting chunks (old and new versions of a policy), and use a faithfulness judge.

Then add the query to the eval set so the fix is tested from then on.

</details>

<details>
<summary><b>Q16. How do you evaluate a RAG system end to end?</b></summary>

Build a golden set of 100–200 real or realistic questions, each with the relevant chunk ids and a reference answer; include questions that have no answer in the corpus. Score retrieval and generation separately:

- **Retrieval:** Recall@K, MRR and nDCG against the labelled chunks. When you have reference answers but no chunk labels, use LLM-judged context precision (are the retrieved chunks relevant?) and context recall (do they cover the reference answer?), as in RAGAS.
- **Generation:** faithfulness (every claim supported by the retrieved context), answer relevance (does it answer the question; RAGAS calls it response relevancy), correctness against the reference, citation accuracy, and the correct "I don't know" rate on unanswerable questions.

Use an LLM judge for the generation metrics, calibrated against 50–100 human labels. Run the suite in CI on every prompt, chunking or model change, and sample production traffic for online evaluation (topic 4).

</details>

<details>
<summary><b>Q17. How do you make a RAG system cite sources and avoid answering beyond them?</b></summary>

Number the chunks in the prompt and instruct the model to cite a number for every claim, to use only the sources, and to give a fixed reply when they don't contain the answer. Validate citations after generation: each cited number must exist, and a judge or an entailment check can confirm that the cited chunk supports the sentence. Provider features help: Claude's citations feature returns the exact passages used (it can't be combined with structured outputs in the same request). Test it with unanswerable questions in the eval set, and track the rate of answers with no citation. See [`rag_answer.py`](code/02_rag/rag_answer.py).

</details>

### Advanced and production

<details>
<summary><b>Q18. Context windows hold a million tokens now. Why still use RAG?</b></summary>

Cost and latency: every request pays for every token in the context. At Claude Sonnet 5.5's $2 per million input tokens (Dec 2026), a 500,000-token prompt costs $1.00 per question; with the corpus in the prompt cache, cache reads at 0.05 times bring it to about $0.05, plus $1.25 each time the cache is written. A RAG prompt with 5 chunks of 500 tokens and some instructions is about 3,000 tokens, or $0.006. Long prompts are also slower to first token. Quality: models use the middle of long contexts less reliably. Scale: most corpora are far larger than any context window. Freshness and access control: retrieval applies per-user permissions and picks up document changes immediately. Long context is the better choice for a single long document or a small, fixed corpus queried many times with caching; many systems combine them by retrieving generously (more and larger chunks) into a long context.

</details>

<details>
<summary><b>Q19. When are agentic RAG and GraphRAG worth their cost?</b></summary>

**Agentic RAG:** the model decides whether to retrieve, picks among indexes or tools (vector search, SQL, web), judges whether the results are sufficient, and searches again. It is worth it for multi-hop questions ("compare the refund policy of our two biggest customers' contracts") and mixed sources. Costs: several LLM calls, higher latency, harder evaluation. **GraphRAG:** an LLM extracts entities and relations, builds a graph, clusters it into communities and summarizes each. It is worth it for corpus-wide questions ("what are the main risks across all incident reports?") that no single chunk answers. Costs: indexing needs an LLM pass over the whole corpus, and the graph must be rebuilt as documents change. Start with hybrid search plus reranking and move up only when evals show a class of questions it fails on.

</details>

<details>
<summary><b>Q20. How do you keep a RAG index up to date and secure?</b></summary>

Track each document's id, version and content hash; on change, delete its old chunks and insert new ones (upsert by document id); on deletion, remove its chunks, which also matters for legal deletion requests. Re-embed the whole corpus when the embedding model changes, building the new index alongside the old one and switching once evals pass. For security, store access groups as chunk metadata and filter in the retrieval query using the requesting user's permissions, so the LLM never sees a chunk the user may not read. Treat retrieved text as untrusted, because a document can contain a prompt injection (topic 7).

Company example: [Notion](case-studies.md#notion-cheaper-vector-search) hashes the text and the metadata of each span, so an edit re-embeds only the text that changed.

</details>

<details>
<summary><b>Q21. Where does latency go in a RAG request, and how do you reduce it?</b></summary>

Typical budget: query rewriting with an LLM (several hundred ms), embedding the query (tens of ms), vector and keyword search (a few to tens of ms), cross-encoder reranking of 50 candidates (tens to a few hundred ms, depending on hardware), and generation (time to first token plus output). Reductions: skip rewriting when there is no chat history; run dense and BM25 searches in parallel; rerank fewer candidates or use a smaller reranker; send fewer, better chunks; stream the answer; cache embeddings of frequent queries and use a semantic cache for repeated questions; use prompt caching for the fixed system prompt.

A worked budget for "answer from 10,000 pages within 2 seconds": embed the query 50 ms, ANN search over the HNSW index 100 ms, rerank the top 50 to the top 5 with a cross-encoder 200 ms, first token 800 ms. That is 1.15 s, which leaves about 0.85 s for network, permission filters and a query rewrite when there is chat history. Give each stage its number, log its p95, and when the total goes over, you know which stage to fix. A semantic cache answers repeated questions without running the pipeline at all.

</details>

<details>
<summary><b>Q22. How do you handle PDFs with tables, charts and scanned pages?</b></summary>

Use a layout-aware parser (Docling, Unstructured, or a cloud document AI service) that detects tables and reading order instead of plain text extraction, which scrambles columns. Convert tables to Markdown or HTML so rows and headers stay together, and keep a small table as one chunk with its caption and section heading. Run OCR on scanned pages. For charts and diagrams, store an LLM- or vision-model-written description alongside the image reference, or use multimodal embeddings. Spot-check parsed output on a sample of documents before indexing: errors at this stage cannot be fixed later in the pipeline.

</details>

### Building the eval set and tuning models

<details>
<summary><b>Q23. You have no labelled queries. How do you build a retrieval eval set, and how many queries do you need?</b></summary>

Use three sources. **Real queries:** take them from search logs, support tickets or a pilot, and label them by pooling. Run several systems (BM25, dense, hybrid), take the union of their top 10, and have a domain expert mark which results are relevant. This is how TREC builds its test collections. **Synthetic queries:** sample chunks and ask an LLM to write a question each chunk answers; the source chunk is the label. They are cheap but biased. The questions tend to reuse the chunk's wording, which flatters BM25. Each one has a single labelled chunk, so a second relevant chunk counts as a miss. And they are easier than real questions. To reduce this, ask for questions in a user's words, drop questions that are answerable without the chunk, review a sample by hand, and keep real queries in the mix. **Unanswerable queries:** add 10–20% that the corpus can't answer, to test refusals.

Size: a Recall@K score over n queries is a proportion, so its standard error is about √(p(1 − p)/n). At p = 0.8 that is 0.057 with 50 queries and 0.04 with 100, so a 3-point difference between two systems on 50 queries is within noise. Compare systems on the same queries (a paired comparison: count the queries each system wins), and look at the queries that changed, not only the average. In [2.7.5](#275-hybrid-search-with-rrf-cross-encoder-reranking-and-an-evaluation), each of the 6 queries moves Recall@1 by 0.167.

</details>

<details>
<summary><b>Q24. When would you fine-tune an embedding model or a reranker?</b></summary>

Do it when evals show retrieval failures caused by domain vocabulary (internal product names, legal or clinical terms, code) and the cheaper fixes have stopped helping: chunking, hybrid search, reranking, contextual notes. Training data is (query, relevant chunk) pairs from logs (clicks, chunks the answer cited) or synthetic questions (Q23). The most useful negatives are hard negatives: chunks that BM25 or the current model ranks highly but that are not relevant. The usual loss is contrastive with in-batch negatives (`MultipleNegativesRankingLoss` in Sentence-Transformers): each query is pulled towards its own chunk and pushed away from the other chunks in the batch. Fine-tune the reranker first when you can. It runs at query time, so a new version needs no re-indexing, while a new embedding model means re-embedding the corpus and building a new index (Q20). Evaluate on held-out real queries, not only on synthetic ones from the same generator, or the gain may reflect the generator's style rather than better retrieval.

</details>

## 2.7 Code

All scripts are in [`code/02_rag/`](code/02_rag/). Install with `pip install numpy faiss-cpu sentence-transformers`. Samples 2.7.1 to 2.7.5 were run on 12 Dec 2026 with the `all-MiniLM-L6-v2` embedding model and the `ms-marco-MiniLM-L-6-v2` cross-encoder (downloaded from Hugging Face on first run); output is shown under each. Samples 2.7.6 and 2.7.7 were syntax-checked but not run (they need an API key and a Postgres server). Sample 2.7.8 needs no extra packages; it was run on 15 Dec 2026 and its 4 tests are in [`test_chunking.py`](code/02_rag/test_chunking.py).

The scripts share a small corpus of 13 help-centre articles and 6 labelled queries in [`corpus.py`](code/02_rag/corpus.py). Three of the articles are error codes that differ by one digit, which is where dense search struggles.

### 2.7.1 Chunking with sentence overlap

File: [`chunking.py`](code/02_rag/chunking.py)

```python
import re

def chunk_text(text: str, max_words: int = 60, overlap_sentences: int = 1):
    """Pack whole sentences into chunks of at most max_words words.
    The last `overlap_sentences` sentences of a chunk are repeated at the start of
    the next one, so a fact that spans a boundary is still retrievable."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks, current = [], []
    for s in sentences:
        if current and sum(len(x.split()) for x in current) + len(s.split()) > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
        current.append(s)
    if current:
        chunks.append(" ".join(current))
    return chunks
```

```text
0 24 words | Refunds are available within 30 days of purchase. Items must be unused and in the original packaging. Digital products cannot be refunded once downloaded.
1 19 words | Digital products cannot be refunded once downloaded. To start a refund, open the order page and choose Request refund.
2 24 words | To start a refund, open the order page and choose Request refund. Refunds reach the original payment method in 5 to 7 business days.
...
```

Input: a 7-sentence refund policy, chunked with `max_words=30`. Each chunk starts with the last sentence of the one before it, so "refunds reach the original payment method in 5 to 7 business days" appears in two chunks and is found whichever one matches.

### 2.7.2 BM25 from scratch

File: [`bm25.py`](code/02_rag/bm25.py)

```python
import math, re
from collections import Counter

STOPWORDS = {"a", "an", "the", "i", "my", "is", "it", "to", "of", "and", "or", "can", "do",
             "does", "what", "how", "if", "on", "in", "we", "you", "your", "until", "has", "been"}

def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]

class BM25:
    """Okapi BM25. k1 limits how much repeated terms count; b controls length normalization."""
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = sum(self.lens) / len(docs)
        df = Counter(term for tf in self.tfs for term in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        out = []
        for tf, dl in zip(self.tfs, self.lens):
            s = 0.0
            for t in tokenize(query):
                if t in tf:
                    num = tf[t] * (self.k1 + 1)
                    den = tf[t] + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                    s += self.idf[t] * num / den
            out.append(s)
        return out
```

```text
what does E1042 mean -> [('e1042', 2.05), ('refund', 0.0), ('digital', 0.0)]
my parcel came broken -> [('refund', 0.0), ('digital', 0.0), ('timeline', 0.0)]
```

BM25 finds the error code exactly but scores 0 for every document on "my parcel came broken", because no document contains those words. The stopword list matters: without it, words like "can" and "until" matched unrelated articles in an earlier run.

### 2.7.3 Dense retrieval with an HNSW index (FAISS)

File: [`dense_hnsw.py`](code/02_rag/dense_hnsw.py)

```python
import faiss
from sentence_transformers import SentenceTransformer
from corpus import DOCS

ids, texts = list(DOCS), list(DOCS.values())
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")   # 384-dim embeddings

# Normalize so that inner product = cosine similarity
doc_vecs = model.encode(texts, normalize_embeddings=True).astype("float32")

index = faiss.IndexHNSWFlat(doc_vecs.shape[1], 32, faiss.METRIC_INNER_PRODUCT)  # M = 32 links per node
index.hnsw.efConstruction = 200     # build-time search width: higher = better graph, slower build
index.add(doc_vecs)
index.hnsw.efSearch = 64            # query-time search width: higher = better recall, slower query

def dense_search(query: str, k: int = 3):
    q = model.encode([query], normalize_embeddings=True).astype("float32")
    scores, idx = index.search(q, k)
    return [(ids[i], round(float(s), 3)) for s, i in zip(scores[0], idx[0])]
```

```text
what does E1042 mean -> [('e1042', 0.512), ('e1043', 0.511), ('e1044', 0.448)]
my parcel came broken -> [('damaged', 0.53), ('e2210', 0.383), ('cancel', 0.327)]
```

Dense search finds the paraphrase ("parcel came broken" → the "arrives damaged" article) but separates E1042 from E1043 by only 0.001.

### 2.7.4 Retrieval metrics

File: [`metrics.py`](code/02_rag/metrics.py)

```python
import math

def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Share of all relevant docs that appear in the top k."""
    return len(set(ranked[:k]) & relevant) / len(relevant)

def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Share of the top k that is relevant."""
    return len(set(ranked[:k]) & relevant) / k

def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant doc (0 if none). MRR = mean over queries."""
    for i, d in enumerate(ranked, start=1):
        if d in relevant:
            return 1 / i
    return 0.0

def ndcg_at_k(ranked: list[str], grades: dict[str, int], k: int) -> float:
    """Graded relevance, discounted by log2(rank + 1), divided by the best possible DCG."""
    dcg = sum((2 ** grades.get(d, 0) - 1) / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1))
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0

# Worked example from section 2.4
ranked = ["X", "A", "Y", "B", "Z"]
grades = {"A": 2, "B": 1}
```

```text
Recall@3    0.5
Precision@3 0.333
RR          0.5
nDCG@5      0.64
```

### 2.7.5 Hybrid search with RRF, cross-encoder reranking, and an evaluation

File: [`hybrid_eval.py`](code/02_rag/hybrid_eval.py) (imports the three files above)

```python
def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion: score(d) = sum of 1 / (k + rank). Uses ranks only,
    so BM25 scores and cosine scores never need to be put on the same scale."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for r, d in enumerate(ranking, start=1):
            scores[d] = scores.get(d, 0) + 1 / (k + r)
    return sorted(scores, key=scores.get, reverse=True)

def rerank(q: str, candidates: list[str], top_n: int = 5) -> list[str]:
    """A cross-encoder reads query and document together: slower, more accurate.
    Run it only on the top candidates from the first stage."""
    pool = candidates[:top_n]
    s = reranker.predict([(q, DOCS[d]) for d in pool])
    return [pool[i] for i in np.argsort(-s)] + candidates[top_n:]

def hybrid_search(q: str, k: int = 3) -> list[str]:
    """BM25 + dense, fused with RRF, then the top 5 reranked by the cross-encoder."""
    return rerank(q, rrf([rank_bm25(q), rank_dense(q)]))[:k]
```

Results over the 6 labelled queries:

| System | Recall@1 | Recall@3 | MRR | nDCG@3 |
| --- | --- | --- | --- | --- |
| BM25 | 0.500 | 0.500 | 0.500 | 0.500 |
| Dense | 0.583 | 0.750 | 0.875 | 0.804 |
| Hybrid (RRF) | 0.583 | 0.917 | 0.917 | 0.910 |
| Hybrid + rerank | 0.750 | 0.917 | 1.000 | 0.971 |

BM25 alone fails the three paraphrased questions. The query that separates the systems is "error E1044 at checkout": dense search ranks E1042 first and leaves E1044 out of its top 3; BM25 ranks E1044 first, so fusion brings it to rank 2 (Recall@3 rises); the cross-encoder then moves it to rank 1 (MRR reaches 1.000). Dense search alone has E1044 at rank 4, so reranking the dense top 5 also reaches MRR 1.000; with a reranking pool of 3, only the hybrid first stage still finds it (exercise 2 in the [teaching notes](#teaching-notes)). The first stage's job is to get the right document into the reranker's pool. Six queries are enough to show the mechanics, not to choose a production system; for that, use 100 or more labelled queries from real traffic.

### 2.7.6 Answer with citations (Anthropic SDK)

File: [`rag_answer.py`](code/02_rag/rag_answer.py). Needs `pip install anthropic` and `ANTHROPIC_API_KEY`; not run here.

```python
from anthropic import Anthropic
from corpus import DOCS
from hybrid_eval import hybrid_search

client = Anthropic()  # reads ANTHROPIC_API_KEY

SYSTEM = """Answer the customer's question using only the numbered sources.
Cite every claim with its source number in square brackets, like [2].
If the sources do not contain the answer, reply exactly: I don't know based on the help articles."""

def answer(question: str, k: int = 3) -> str:
    doc_ids = hybrid_search(question, k)
    sources = "\n".join(f"[{i}] {DOCS[d]}" for i, d in enumerate(doc_ids, start=1))
    resp = client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=300,
        system=SYSTEM,
        messages=[{
            "role": "user",
            "content": f"<sources>\n{sources}\n</sources>\n\nQuestion: {question}",
        }],
    )
    return next(b.text for b in resp.content if b.type == "text")

print(answer("How long do refunds take, and what if I paid with a gift card?"))
print(answer("Do you ship to Antarctica?"))   # not in the sources: expect "I don't know"
```

### 2.7.7 The same pipeline in Postgres with pgvector

File: [`pgvector.sql`](code/02_rag/pgvector.sql). Not run here (no Postgres server); syntax follows the pgvector README. Since pgvector 1.0.0, HNSW iterative scans are on by default, so the tenant filter in the dense search still returns 50 rows when most chunks belong to other tenants (Q11).

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE chunks (
    id         bigserial PRIMARY KEY,
    doc_id     text NOT NULL,
    tenant_id  text NOT NULL,                 -- access control: users only see their tenant's chunks
    content    text NOT NULL,
    embedding  vector(384) NOT NULL,
    tsv        tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX ON chunks USING gin (tsv);

-- Hybrid search: top 50 from each retriever, fused with RRF (k = 60)
WITH dense AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> $1) AS r
    FROM chunks WHERE tenant_id = $2
    ORDER BY embedding <=> $1 LIMIT 50
), keyword AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, q) DESC) AS r
    FROM chunks, plainto_tsquery('english', $3) AS q
    WHERE tenant_id = $2 AND tsv @@ q
    ORDER BY ts_rank_cd(tsv, q) DESC LIMIT 50
)
SELECT c.id, c.content,
       COALESCE(1.0 / (60 + d.r), 0) + COALESCE(1.0 / (60 + k.r), 0) AS rrf_score
FROM dense d
FULL OUTER JOIN keyword k ON k.id = d.id
JOIN chunks c ON c.id = COALESCE(d.id, k.id)
ORDER BY rrf_score DESC
LIMIT 5;
```

`<=>` is cosine distance (1 − cosine similarity). The `tenant_id` filter sits inside both retrievers, so a user can never retrieve another tenant's chunks. The final step joins only the two lists of at most 50 rows each; an earlier version started from `chunks` and scanned the whole table to find them. The `FULL OUTER JOIN` keeps a chunk found by only one retriever, as in the [pgvector-python example](https://github.com/pgvector/pgvector-python/blob/master/examples/hybrid_search/rrf.py). The join and scoring were checked in SQLite on 20 Dec 2026 with mock rank lists; the full query was not run against Postgres. `$1`, `$2` and `$3` are bind parameters (query vector, tenant, query text), so user input never goes into the SQL string.

### 2.7.8 Heading-aware chunking vs fixed-size chunking

File: [`heading_chunking.py`](code/02_rag/heading_chunking.py). Tests: [`test_chunking.py`](code/02_rag/test_chunking.py) (`pytest code/02_rag/test_chunking.py`).

```python
def fixed_size_chunks(text: str, size: int = 60, overlap: float = 0.15) -> list[str]:
    """Windows of `size` words, each starting `size * (1 - overlap)` words after the last."""
    words = text.split()
    step = max(1, int(size * (1 - overlap)))
    chunks, i = [], 0
    while True:
        chunks.append(" ".join(words[i:i + size]))
        if i + size >= len(words):
            return chunks
        i += step

def heading_chunks(text: str, max_words: int = 60, overlap: float = 0.15) -> list[str]:
    """Split at Markdown headings, pack paragraphs up to max_words, repeat the last
    ~15% of words at the start of the next chunk in the same section, and prefix each
    chunk with its heading path (for example 'Help centre > Refunds')."""
    chunks, path = [], []
    sections = re.split(r"^(#{1,6} .+)$", text, flags=re.M)
    body_for = {}
    order = []
    for part in sections:
        m = re.match(r"^(#{1,6}) (.+)$", part.strip())
        if m:
            level = len(m.group(1))
            path = path[: level - 1] + [m.group(2).strip()]
            key = " > ".join(path)
            order.append(key)
            body_for[key] = ""
        elif order:
            body_for[order[-1]] += part
    for key in order:
        paragraphs = [" ".join(p.split()) for p in body_for[key].split("\n\n") if p.strip()]
        current: list[str] = []
        for para in paragraphs:
            words = para.split()
            if current and len(current) + len(words) > max_words:
                chunks.append(f"{key}: " + " ".join(current))
                keep = max(1, int(len(current) * overlap))
                current = current[-keep:]
            current += words
        if current:
            chunks.append(f"{key}: " + " ".join(current))
    return chunks
```

The script chunks a four-section help-centre page both ways, indexes each set of chunks with the BM25 class from [2.7.2](#272-bm25-from-scratch), and checks whether the top chunk for each of 6 questions contains the answer.

```text
Chunk 1 of each method:
  fixed:   cycle. When you downgrade, the change starts at the next billing date. ## Refunds Annual plans can be cancelled for a full refund within 14 days of purchase. After 14 days, the plan stays active until the end of the term and is not refunded. The money goes back to the original payment method. It usually arrives in 5 to
  heading: Help centre > Refunds: Annual plans can be cancelled for a full refund within 14 days of purchase. After 14 days, the plan stays active until the end of the term and is not refunded. The money goes back to the original payment method. It usually arrives in 5 to 7 business days, and card issuers can take up to 10.

Fixed-size (60 words, 15% overlap): 4 chunks
  MISS 'how long does a refund take to arrive' -> chunk 1: cycle. When you downgrade, the change starts at the next billing date....
  hit  'can I get my money back on an annual plan' -> chunk 1: cycle. When you downgrade, the change starts at the next billing date....
  MISS 'what happens to the price when I downgrade' -> chunk 0: # Help centre ## Plans and billing We offer three plans: Starter, Team...
  hit  'I lost my second factor for two-step verification' -> chunk 2: original payment method. It usually arrives in 5 to 7 business days, a...
  hit  'how long is the data export link valid' -> chunk 3: the ten recovery codes you saved at setup. Each code works once. ## Da...
  hit  'can I use SMS codes for account security' -> chunk 2: original payment method. It usually arrives in 5 to 7 business days, a...
  top-1 hit rate: 4/6

Heading-aware (max 60 words, 15% overlap): 4 chunks
  hit  'how long does a refund take to arrive' -> chunk 1: Help centre > Refunds: Annual plans can be cancelled for a full refund...
  ...
  top-1 hit rate: 6/6
```

What the output shows: the fixed-size chunk 1 starts at the end of the billing section, crosses into Refunds, and cuts "5 to 7 business days" in half. The refund-time question then misses: the chunk with the full answer starts at "original payment method", which has neither the word "refund" nor its heading. The downgrade question misses because chunk 0 ends in the middle of the answer ("the change starts at the") and also contains "price", so it outranks chunk 1, which has the full sentence. Heading-aware chunks keep each section whole, and the heading path gives BM25 (and an embedding model) the topic words the answer sentence lacks. This is a small, hand-written document, so treat 6/6 vs 4/6 as an illustration, not a benchmark; on your own corpus, compare chunking methods with Recall@K on labelled queries ([2.7.4](#274-retrieval-metrics)). The demo uses 60 words to keep the output short; in production use 400–800 tokens.

## 2.8 Build project

**Chat with your PDFs, with citations**

1. Parse 20–50 PDFs with Docling (public reports or papers work well); keep page numbers.
2. Chunk by section with overlap; store chunks in pgvector or Chroma with document and page metadata.
3. Implement hybrid search with RRF and a cross-encoder reranker, reusing [`hybrid_eval.py`](code/02_rag/hybrid_eval.py).
4. Answer with numbered citations that show document name and page; reply "not found" when the sources don't cover the question.
5. Write 50 questions with the expected document and page, including 10 the PDFs cannot answer. Report Recall@5, MRR, and the share of unanswerable questions correctly refused.
6. Change one thing at a time (chunk size, reranker on/off, contextual notes) and keep a table of the results.

Done when: you can show the results table and explain why each change helped or hurt.

## Teaching notes

For a lead teaching this topic to analysts and data scientists who know Python, SQL and statistics but are new to LLM systems.

### Before you start

- **From topic 1:** what an embedding is, the context window, and why tokens cost money ([1.2](01-llm-basics.md#12-key-concepts)).
- **What they already know:** retrieval is a ranking problem, like a recommender system. Recall@K, MRR and nDCG are the same metrics used for recommendations and search ranking, and BM25 is a refined TF-IDF. Start from that: RAG adds a generation step after a ranking system they can already evaluate.
- **Needed:** cosine similarity, a proportion's standard error (Q23), and SQL joins and window functions ([2.7.7](#277-the-same-pipeline-in-postgres-with-pgvector)).

### Common misconceptions

| Belief | What is true | Where |
| --- | --- | --- |
| A wrong RAG answer means the LLM is the problem | Most failures happen earlier: parsing, chunking, the embedding or a filter. Check whether the right chunk was retrieved before changing the prompt | Q15 |
| Embedding search is better than keyword search | It matches meaning but blurs exact tokens: E1042 and E1043 score 0.512 and 0.511 | [2.7.3](#273-dense-retrieval-with-an-hnsw-index-faiss), Q8 |
| A cosine score above some threshold means "relevant" | Scores aren't calibrated: their range differs by model and by query. Use ranks for fusion (RRF) and a labelled eval set for thresholds | Q5, Q8 |
| More chunks in the prompt give better answers | Extra chunks cost tokens, add conflicting text and fall in the middle of the context. Send fewer, better chunks after reranking | Q13, Q18 |
| The top MTEB model is the best for my data | Leaderboard rank often does not carry over to a domain. Test 2–3 models on your own queries | Q4 |
| Permissions can be checked on the final answer | By then the model has read the chunk. Filter inside the retrieval query | Q11, Q20 |

### The hardest idea, explained

**Why retrieval has two stages, and what each stage is for.** A bi-encoder embeds every document once, offline. At query time it embeds only the query and compares vectors. A cross-encoder reads the query and a document together, so it has to run once for every candidate at query time.

Measured on this laptop's CPU (Apple arm64, 20 Dec 2026) with the models from [2.7.5](#275-hybrid-search-with-rrf-cross-encoder-reranking-and-an-evaluation) and short help-centre documents:

| Step | Time |
| --- | --- |
| Embed the query (bi-encoder) | 4.4 ms |
| Brute-force dot products against 100,000 vectors | 2.3 ms |
| Cross-encoder, per query–document pair | 1.0 ms |
| Cross-encoder on 50 candidates | 50 ms |
| Cross-encoder on 1,000,000 documents | about 17 minutes |

Real chunks of a few hundred tokens are slower per pair than these short documents. The conclusion holds either way: the cross-encoder can only see a small pool. So the stages have different jobs. **Stage 1 (BM25, dense, fused with RRF) has to get the right document into the pool**: this is a recall problem. **Stage 2 (the reranker) has to put the right document first**: this is a precision problem. In [2.7.5](#275-hybrid-search-with-rrf-cross-encoder-reranking-and-an-evaluation), dense search puts E1044 at rank 4. A reranker with a pool of 5 recovers it, and a reranker with a pool of 3 never sees it (exercise 2). A teaching analogy is hiring: a recruiter screens 1,000 CVs quickly by keywords and a quick read, and the panel interviews 5 in depth. A panel can't fix a shortlist that left out the best candidate, and that is why recall comes first.

### Exercises

**1. By hand: fuse two rankings.** For "error E1044 at checkout", BM25 returns `e1044, e1043, e1042` and dense search returns `e1042, e2210, e1043, e1044`. Compute the RRF scores with k = 60 and give the fused top 3. What are Recall@3 and the reciprocal rank, given that only `e1044` is relevant?

<details>
<summary>Answer</summary>

- e1042: 1/(60 + 3) + 1/(60 + 1) = 0.015873 + 0.016393 = 0.032266
- e1044: 1/(60 + 1) + 1/(60 + 4) = 0.016393 + 0.015625 = 0.032018
- e1043: 1/(60 + 2) + 1/(60 + 3) = 0.016129 + 0.015873 = 0.032002
- e2210: 1/(60 + 2) = 0.016129

Fused top 3: e1042, e1044, e1043, which is what `rrf()` in [`hybrid_eval.py`](code/02_rag/hybrid_eval.py) returns. Recall@3 = 1 and RR = 0.5. The scores of e1044 and e1043 differ by 0.000016: a document that both lists rank fairly well beats one that only one list ranks first. That is why a reranker comes next.

</details>

**2. Change a script: does the first stage matter if you rerank?** In [`hybrid_eval.py`](code/02_rag/hybrid_eval.py), add four systems to `evaluate()`: dense or hybrid as the first stage, followed by `rerank(q, ..., top_n=3)` or `top_n=5`. For example: `"Dense + rerank 3": lambda q: rerank(q, rank_dense(q), top_n=3)`. Predict the Recall@3 and MRR of each before running. Hint: where does dense search rank E1044?

<details>
<summary>Answer</summary>

Run on 20 Dec 2026:

```text
dense  + rerank top 3: Recall@3 0.750  MRR 0.875
dense  + rerank top 5: Recall@3 0.917  MRR 1.000
hybrid + rerank top 3: Recall@3 0.917  MRR 1.000
hybrid + rerank top 5: Recall@3 0.917  MRR 1.000
```

Dense search ranks E1044 fourth. With a pool of 5 the reranker sees it and moves it to first, so the dense first stage is enough. With a pool of 3 the reranker never sees it, and only the hybrid first stage, where BM25 contributes, gets it into the pool. Pool size and first-stage recall trade off against each other: a bigger pool costs reranker time (1 ms per pair here), and a better first stage costs a second index. Also tried: changing the RRF k to 1 or 1,000 left every score unchanged on these 6 queries. Say that too. Not every parameter matters on every dataset, and the eval set is how you find out.

</details>

**3. Design: an HR policy assistant.** Employees in three countries ask questions about leave, travel and benefits. Each policy has a country, an owner group, and a new version every quarter. Managers can see policies that other employees can't. Last quarter's version must never be cited. Sketch the index schema, the retrieval query and the eval set.

<details>
<summary>Answer</summary>

- **Schema (one row per chunk):** chunk id, document id, version, `is_current`, effective date, country, access group, heading path, content, embedding, and a content hash.
- **Updates:** upsert by document id. When a new version arrives, set `is_current = false` on the old version's chunks (or delete them) in the same transaction (Q20).
- **Retrieval:** filter on `is_current`, the user's country (plus "global") and the user's access groups inside both the dense and the keyword search, as `tenant_id` is in [2.7.7](#277-the-same-pipeline-in-postgres-with-pgvector). Then fuse with RRF and rerank.
- **Prompt:** cite the document title and effective date for each claim, and give a fixed reply when the sources don't cover the question.
- **Eval set:**
  - the same question asked from each country, where the right answer differs;
  - questions a manager can answer and an employee must not;
  - questions whose answer changed this quarter, to catch an old version being cited;
  - unanswerable questions.
  - Score Recall@5 separately for each slice, because an average can hide a country that fails.
- **Security:** treat policy text as untrusted input (topic 7).

</details>

### How to check understanding

Ask these in a 1:1. A good answer includes the points listed.

1. **"Recall@5 went from 0.80 to 0.84 on 50 queries. Do we ship?"** That is 2 queries. The standard error is about 0.057 per system, so the gain is within noise. Look at which queries changed and why, compare the systems query by query, and add queries before deciding (Q23).
2. **"Why does keyword search beat embeddings on 'E1044'?"** An embedding compresses the text into one vector, and codes that differ by one character land almost in the same place. BM25 matches the exact token, and a rare token gets a high IDF. Then: what would you build? Hybrid search with RRF.
3. **"Where do you put the permission filter, and what goes wrong if it's applied after the vector search?"** Inside the retrieval query. Post-filtering can return zero rows for a selective filter, and filtering after generation leaks text the user may not read. pgvector 1.0's iterative scans keep scanning until enough rows pass the filter (Q11).

---

[← Back to contents](README.md) · Previous: [← 1. LLM basics](01-llm-basics.md) · Next: [3. AI agents, memory and MCP →](03-ai-agents-memory-and-mcp.md)
