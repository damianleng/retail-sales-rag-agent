-- PostgreSQL + pgvector: retrieval documents, agent run logs, and MLflow's backend store.
-- Runs once, when the db container's data volume is first created.

CREATE EXTENSION IF NOT EXISTS vector;

-- Retrieval documents (built by agent/ingest_docs.py). 384 dims = BAAI/bge-small-en-v1.5.
CREATE TABLE IF NOT EXISTS rag_documents (
    id         BIGSERIAL PRIMARY KEY,
    source     TEXT NOT NULL,
    title      TEXT NOT NULL,
    content    TEXT NOT NULL,
    metadata   JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding  vector(384) NOT NULL
);
CREATE INDEX IF NOT EXISTS rag_documents_embedding_hnsw
    ON rag_documents USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS rag_documents_doc_type
    ON rag_documents ((metadata->>'doc_type'));

CREATE TABLE IF NOT EXISTS rag_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- One row per /ask call (used by the evaluation and the report).
CREATE TABLE IF NOT EXISTS agent_runs (
    run_id             UUID PRIMARY KEY,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    question           TEXT NOT NULL,
    resolved_question  TEXT,
    config             CHAR(1) NOT NULL,
    model              TEXT NOT NULL,
    answer             JSONB NOT NULL,
    answer_type        TEXT,
    tool_calls         JSONB NOT NULL DEFAULT '[]'::jsonb,
    latency_ms         INTEGER,
    input_tokens       INTEGER,
    output_tokens      INTEGER,
    cache_read_tokens  INTEGER,
    llm_calls          INTEGER
);
CREATE INDEX IF NOT EXISTS agent_runs_config ON agent_runs (config, created_at);

-- Separate database for MLflow's tracking and model-registry metadata.
SELECT 'CREATE DATABASE mlflow'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'mlflow')\gexec
