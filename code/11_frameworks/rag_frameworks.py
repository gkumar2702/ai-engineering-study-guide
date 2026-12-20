"""The same retrieval task in plain Python, LangChain and LlamaIndex, with each framework's defaults and with
settings matched to the embedding model.

Corpus: the explanatory sections of topics 1-10 of this guide (no Q&A, code or link tables), about 22,000 words.
LlamaIndex embeds each chunk's metadata (here file name and section heading) with its text by default;
LangChain embeds only the text. The token columns count what each embedder actually receives.
Questions: 32 paraphrased questions, each with a phrase that the answer must contain. A question counts as a
hit if any of the top-k retrieved chunks contains the phrase, so the metric works for any chunking.
All pipelines use the same embedding model (all-MiniLM-L6-v2, which reads at most 256 tokens per text) and
cosine similarity. Only chunking and top-k differ.
Run: python rag_frameworks.py
Needs: pip install sentence-transformers langchain-core langchain-text-splitters llama-index-core
"""
import glob
import os
import re
import time

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
MAX_TOKENS = MODEL.max_seq_length                     # 256: longer texts are cut before embedding

QUESTIONS = [
    ("How many bytes of KV cache does each token use in Llama 3 8B?", "131,072 bytes"),
    ("What is the hidden size of each token vector in Llama 3 8B?", "4,096 in Llama 3 8B"),
    ("How big are the vocabularies of current language models?", "32,000 to more than 250,000"),
    ("Which values of the BM25 length-normalisation parameter are typical?", "b = 0.75"),
    ("How many candidates should go to the cross-encoder reranker?", "top 20 to 50 candidates"),
    ("Do MCP servers have to implement authorization?", "authorization is optional in the spec"),
    ("How do pass@k and pass^k depend on the success rate of one trial?", "1 − (1 − p)^k"),
    ("How many traces should I read before writing evaluators?", "Read 50 to 100 traces"),
    ("Which distribution does the paired test for two models use on the disagreeing tasks?", "Binomial(fixed + broken, 0.5)"),
    ("What is the shortest prompt prefix that prompt caching will store?", "minimum cacheable prefix is 512 tokens"),
    ("What do prompt cache writes cost compared with normal input tokens?", "Writes cost 1.25×"),
    ("How many cache breakpoints can one request set?", "up to 4 breakpoints"),
    ("What fields does each step of a trace record?", "start time, a duration, a status and attributes"),
    ("How many requests are open at the same time at peak in the support assistant estimate?", "about 460 requests are in flight"),
    ("What does sending easy questions to the small model save per day?", "about $3,800 a day"),
    ("How should personal data be masked before it reaches the model?", "typed placeholders"),
    ("How does a backdoor planted in training data behave?", "a trigger phrase that changes behaviour"),
    ("How is a jailbreak different from prompt injection?", "targets the model's own safety training"),
    ("Why does a new GPU replica take long to start serving?", "CUDA graph capture"),
    ("In what steps should traffic move to a new model version?", "Route 1%, then 5%, 25%, 50%"),
    ("What happened when weights were rounded to 4 bits with a single scale for the whole tensor?", "one scale per tensor broke the model"),
    ("Why do 4-bit weights make token generation faster at small batch sizes?", "reduces the bytes read per step"),
    ("How many trainable parameters does a rank-16 adapter add to a 4096 by 4096 matrix?", "from 16.8M to 131k"),
    ("How much smaller is the trainable parameter count with LoRA on GPT-3?", "10,000 times fewer trainable parameters"),
    ("What hardware did the QLoRA authors use for the 65B model?", "one 48 GB GPU"),
    ("Why is OFFSET slow for deep pages?", "read and discard 100,000 rows"),
    ("How long does Stripe keep idempotency keys?", "after at least 24 hours"),
    ("How many server-sent event streams can a browser keep open to one site without HTTP/2?", "only 6 connections per domain"),
    ("How can many workers take jobs from a Postgres table without waiting on each other?", "SKIP LOCKED` lets many workers"),
    ("Which scrypt parameters does OWASP require?", "scrypt with N=2^17, r=8, p=1"),
    ("What is the default transaction isolation in Postgres?", "Postgres defaults to Read Committed"),
    ("How do you publish an event reliably together with a database write?", "Write the message to an `outbox` table"),
]


def load_sections() -> list[tuple[str, str, str]]:
    """(file, section heading, text) for each explanatory ## section of topics 1-10."""
    out = []
    paths = [p for p in sorted(glob.glob(os.path.join(ROOT, "[0-9][0-9]-*.md")))
             if int(os.path.basename(p)[:2]) <= 10]           # topics 1-10 only; topic 11 quotes this experiment
    for path in paths:
        text = re.sub(r"```.*?```", "", open(path).read(), flags=re.S)
        for sec in re.split(r"(?m)^## ", text)[1:]:
            head, _, body = sec.partition("\n")
            if re.match(r"[\d.]+ (Interview Q&A|Code|Read and watch|Build project)|Contents|Teaching notes", head):
                continue
            out.append((os.path.basename(path), head.strip(), body.strip()))
    return out


def embed(texts: list[str]) -> np.ndarray:
    return MODEL.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)


def n_tokens(text: str) -> int:
    return len(MODEL.tokenizer(text, add_special_tokens=True)["input_ids"])


# ---- 1. plain Python ---------------------------------------------------------------------------------------
def plain_chunks(sections, words: int = 120, overlap: int = 30) -> list[str]:
    """Windows of `words` words inside each section, prefixed with the topic and section heading."""
    chunks = []
    for file, head, body in sections:
        w = body.split()
        for start in range(0, max(1, len(w) - overlap), words - overlap):
            chunks.append(f"{file[3:-3]} / {head}: " + " ".join(w[start:start + words]))
    return chunks


class PlainRetriever:
    def __init__(self, chunks: list[str]):
        self.chunks, self.vectors = chunks, embed(chunks)

    def search(self, query: str, k: int) -> list[str]:
        scores = self.vectors @ embed([query])[0]
        return [self.chunks[i] for i in np.argsort(-scores)[:k]]


# ---- 2. LangChain ------------------------------------------------------------------------------------------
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


# ---- evaluation --------------------------------------------------------------------------------------------
def evaluate(search) -> dict:
    """hit@3 and the context it costs, plus hit rate when the retrieved text is capped at a token budget."""
    res = {"hit@3": 0, "ctx@3": 0, "hit@400": 0, "hit@1200": 0, "ms": 0.0}
    for q, phrase in QUESTIONS:
        start = time.perf_counter()
        ranked = search(q, 20)
        res["ms"] += (time.perf_counter() - start) * 1000 / len(QUESTIONS)
        res["hit@3"] += any(phrase in c for c in ranked[:3]) / len(QUESTIONS)
        res["ctx@3"] += sum(n_tokens(c) for c in ranked[:3]) / len(QUESTIONS)
        for budget in (400, 1200):                     # take chunks in rank order while they fit (at least one)
            used, found = 0, False
            for i, c in enumerate(ranked):
                used += n_tokens(c)
                if i > 0 and used > budget:
                    break
                found |= phrase in c
            res[f"hit@{budget}"] += found / len(QUESTIONS)
    return res


def describe(embedded: list[str]) -> str:
    """Token statistics of the text the embedder actually receives."""
    toks = [n_tokens(c) for c in embedded]
    return f"{len(embedded):>6}{int(np.median(toks)):>8}{sum(t > MAX_TOKENS for t in toks) / len(toks):>7.0%}"


if __name__ == "__main__":
    sections = load_sections()
    missing = [p for _, p in QUESTIONS if not any(p in body for _, _, body in sections)]
    assert not missing, missing
    embed([q for q, _ in QUESTIONS])                  # warm-up, so the first pipeline is not charged for it
    words = sum(len(b.split()) for *_, b in sections)
    print(f"Corpus: {len(sections)} sections, {words:,} words; {len(QUESTIONS)} questions (1 question = 3.1 points); "
          f"embedder reads {MAX_TOKENS} tokens\n")
    print(f"{'pipeline':<46}{'chunks':>6}{'med tok':>8}{'>256':>7}{'hit@3':>7}{'ctx@3':>7}"
          f"{'hit<=400':>9}{'hit<=1200':>10}{'build s':>8}{'query ms':>9}")

    def run(label, build):
        start = time.perf_counter()
        search, embedded = build()
        built = time.perf_counter() - start
        r = evaluate(search)
        print(f"{label:<46}{describe(embedded)}{r['hit@3']:>7.0%}{r['ctx@3']:>7.0f}{r['hit@400']:>9.0%}"
              f"{r['hit@1200']:>10.0%}{built:>8.1f}{r['ms']:>9.1f}")

    def plain(words=120, overlap=30):
        r = PlainRetriever(plain_chunks(sections, words, overlap))
        return r.search, r.chunks

    def lc(**kw):
        store, _, embedded = langchain_retriever(sections, **kw)
        return (lambda q, k: [d.page_content for d in store.similarity_search(q, k=k)]), embedded

    def li(**kw):
        index, _, embedded = llamaindex_retriever(sections, **kw)
        return (lambda q, k: [n.node.get_content() for n in index.as_retriever(similarity_top_k=k).retrieve(q)]), embedded

    run("plain: 120 words + section heading", plain)
    run("plain: 120 words, no heading", lambda: (lambda r: (r.search, r.chunks))(
        PlainRetriever([c.split(": ", 1)[1] for c in plain_chunks(sections)])))
    run("LangChain defaults (4,000 chars)", lc)
    run("LangChain, 700 chars, 100 overlap", lambda: lc(chunk_size=700, chunk_overlap=100))
    run("LlamaIndex defaults (1,024 tokens)", li)
    run("LlamaIndex, 160 tokens, 30 overlap", lambda: li(chunk_size=160, chunk_overlap=30))
    run("LlamaIndex, 160 tokens, metadata not embedded", lambda: li(chunk_size=160, chunk_overlap=30, embed_metadata=False))
