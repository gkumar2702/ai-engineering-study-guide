-- RAG storage in Postgres with pgvector: dense search, keyword search and hybrid RRF in SQL.
-- Not run as part of this guide (no Postgres server here); syntax follows the pgvector README.
-- $1 = query embedding, $2 = tenant id, $3 = query text.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE chunks (
    id         bigserial PRIMARY KEY,
    doc_id     text NOT NULL,
    tenant_id  text NOT NULL,                 -- access control: users only see their tenant's chunks
    content    text NOT NULL,
    embedding  vector(384) NOT NULL,          -- all-MiniLM-L6-v2 output size
    tsv        tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);

-- HNSW index for cosine distance (pgvector defaults: m = 16, ef_construction = 64)
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
-- GIN index for full-text (keyword) search
CREATE INDEX ON chunks USING gin (tsv);

-- Dense top 5 for one tenant. <=> is cosine distance (1 - cosine similarity).
SET hnsw.ef_search = 100;                   -- query-time search width (default 40)
SET hnsw.iterative_scan = strict_order;     -- keep scanning when the WHERE filter removes results (default from pgvector 1.0)
SELECT id, content, 1 - (embedding <=> $1) AS cosine_sim
FROM chunks
WHERE tenant_id = $2
ORDER BY embedding <=> $1
LIMIT 5;

-- Hybrid search: top 50 from each retriever, fused with reciprocal rank fusion (k = 60)
WITH dense AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> $1) AS r
    FROM chunks
    WHERE tenant_id = $2
    ORDER BY embedding <=> $1
    LIMIT 50
), keyword AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, q) DESC) AS r
    FROM chunks, plainto_tsquery('english', $3) AS q
    WHERE tenant_id = $2 AND tsv @@ q
    ORDER BY ts_rank_cd(tsv, q) DESC
    LIMIT 50
)
SELECT c.id, c.content,
       COALESCE(1.0 / (60 + d.r), 0) + COALESCE(1.0 / (60 + k.r), 0) AS rrf_score
FROM dense d
FULL OUTER JOIN keyword k ON k.id = d.id         -- keeps chunks found by only one retriever
JOIN chunks c ON c.id = COALESCE(d.id, k.id)     -- joins at most 100 rows, no full-table scan
ORDER BY rrf_score DESC
LIMIT 5;
