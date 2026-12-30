-- Enable pgvector extension (pgvector 0.8.x in pgvector/pgvector:pg17)
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    id            BIGSERIAL PRIMARY KEY,
    doc_name      TEXT NOT NULL,
    page_number   INTEGER NOT NULL CHECK (page_number > 0),
    chunk_index   INTEGER NOT NULL CHECK (chunk_index >= 0),
    chunk_config  TEXT NOT NULL,
    content       TEXT NOT NULL,
    token_count   INTEGER CHECK (token_count IS NULL OR token_count >= 0),
    tsv           TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    embedding     VECTOR(768) NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_chunk_identity UNIQUE (doc_name, page_number, chunk_index, chunk_config)
);

-- 1. HNSW cosine distance index (can be created on an empty table, unlike IVFFlat)
CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 2. GIN index for PostgreSQL full-text search (ts_rank_cd)
CREATE INDEX IF NOT EXISTS idx_document_chunks_tsv_gin
    ON document_chunks
    USING gin (tsv);

-- 3. Composite B-tree index for chunk_config benchmarking and doc filtering
CREATE INDEX IF NOT EXISTS idx_document_chunks_config_doc
    ON document_chunks (chunk_config, doc_name);