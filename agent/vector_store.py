"""Embeddings (local fastembed model) and the pgvector-backed document store."""

import threading

import numpy as np
import psycopg
from fastembed import TextEmbedding
from pgvector.psycopg import register_vector

from config import settings

_model: TextEmbedding | None = None
_model_lock = threading.Lock()


def embedder() -> TextEmbedding:
    """bge-small-en-v1.5 as quantized ONNX: CPU only, no API key, 384 dimensions."""
    global _model
    with _model_lock:
        if _model is None:
            _model = TextEmbedding(settings.embedding_model, cache_dir=settings.embedding_cache_dir)
        return _model


def embed_query(text: str) -> np.ndarray:
    return next(iter(embedder().query_embed(text)))


def embed_passages(texts: list[str]) -> list[np.ndarray]:
    return list(embedder().passage_embed(texts))


def connect() -> psycopg.Connection:
    conn = psycopg.connect(settings.pg_dsn, autocommit=True)
    register_vector(conn)
    return conn


def search(query: str, k: int, doc_type: str | None = None) -> list[dict]:
    """Top-k documents by cosine similarity, optionally filtered by metadata doc_type."""
    vec = embed_query(query)
    sql = (
        "SELECT title, content, metadata, 1 - (embedding <=> %(v)s) AS score "
        "FROM rag_documents "
        + ("WHERE metadata->>'doc_type' = %(t)s " if doc_type else "")
        + "ORDER BY embedding <=> %(v)s LIMIT %(k)s"
    )
    with connect() as conn:
        rows = conn.execute(sql, {"v": vec, "t": doc_type, "k": k}).fetchall()
    return [
        {"title": t, "content": c, "metadata": m, "score": round(float(s), 4)}
        for t, c, m, s in rows
    ]
