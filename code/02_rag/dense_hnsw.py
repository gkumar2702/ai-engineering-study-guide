import faiss
import numpy as np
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

for q in ["what does E1042 mean", "my parcel came broken"]:
    print(q, "->", dense_search(q))
