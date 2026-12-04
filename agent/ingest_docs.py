"""Build the retrieval documents and load them into pgvector (rag_documents).

Sources:
  1. docs/*.md                - hand-written schema, metric and dataset notes
  2. generated from the lake  - one document per event (dates by year) and one yearly
                                sales summary per store x category

Re-embeds only when the document set changes (content hash stored in rag_meta).
Run: python ingest_docs.py [--force]
"""

import hashlib
import json
import os
import sys

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

import vector_store
from db_connector import get_db

DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")


def _front_matter(text: str) -> tuple[dict, str]:
    meta = {}
    if text.startswith("---"):
        _, header, text = text.split("---", 2)
        for line in header.strip().splitlines():
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip()
    return meta, text.strip()


def markdown_docs() -> list[dict]:
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2")], strip_headers=False
    )
    size_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=100)
    docs = []
    for name in sorted(os.listdir(DOCS_DIR)):
        if not name.endswith(".md"):
            continue
        with open(os.path.join(DOCS_DIR, name)) as f:
            meta, body = _front_matter(f.read())
        for section in size_splitter.split_documents(header_splitter.split_text(body)):
            title = section.metadata.get("h2") or section.metadata.get("h1") or name
            docs.append({
                "source": f"docs/{name}",
                "title": title,
                "content": section.page_content,
                "metadata": {"doc_type": meta.get("doc_type", "dataset")},
            })
    return docs


def event_docs(db) -> list[dict]:
    rows = db.run_select("""
        WITH e AS (
            SELECT event_name_1 AS name, event_type_1 AS type, date FROM dim_calendar WHERE event_name_1 IS NOT NULL
            UNION ALL
            SELECT event_name_2, event_type_2, date FROM dim_calendar WHERE event_name_2 IS NOT NULL
        )
        SELECT name, ANY_VALUE(type), list(strftime(date, '%Y-%m-%d (%A)') ORDER BY date)
        FROM e GROUP BY name ORDER BY name
    """, max_rows=500).rows
    return [{
        "source": "generated:dim_calendar",
        "title": f"Event: {name}",
        "content": (f"{name} is a {etype} event in the calendar. It falls on: {', '.join(dates)}. "
                    f"Filter with event_name_1 = '{name}' OR event_name_2 = '{name}' in dim_calendar."),
        "metadata": {"doc_type": "event", "event": name, "event_type": etype},
    } for name, etype, dates in rows]


def summary_docs(db) -> list[dict]:
    rows = db.run_select("""
        WITH y AS (
            SELECT a.store_id, s.state_id, i.cat_id, year(a.date) AS year,
                   SUM(a.units) AS units, SUM(a.revenue) AS revenue,
                   COUNT(DISTINCT a.date) AS days, MIN(a.date) AS first_day, MAX(a.date) AS last_day
            FROM agg_store_dept_daily a
            JOIN (SELECT DISTINCT dept_id, cat_id FROM dim_item) i USING (dept_id)
            JOIN dim_store s USING (store_id)
            GROUP BY ALL
        )
        SELECT *, ROUND(100 * revenue / SUM(revenue) OVER (PARTITION BY state_id, cat_id, year), 1) AS share_of_state
        FROM y ORDER BY store_id, cat_id, year
    """, max_rows=1000).rows
    docs = []
    for store, state, cat, year, units, revenue, days, first, last, share in rows:
        partial = "" if days >= 365 else f" (partial year: {first} to {last})"
        docs.append({
            "source": "generated:agg_store_dept_daily",
            "title": f"{store} {cat} {year} summary",
            "content": (f"Store {store} ({state}), category {cat}, year {year}{partial}: "
                        f"{int(units):,} units sold, revenue ${revenue:,.0f}, "
                        f"{share}% of {state} {cat} revenue that year."),
            "metadata": {"doc_type": "summary", "store_id": store, "state_id": state,
                         "cat_id": cat, "year": int(year)},
        })
    return docs


def ingest(force: bool = False) -> int:
    db = get_db()
    docs = markdown_docs() + event_docs(db) + summary_docs(db)
    digest = hashlib.sha256(json.dumps(docs, sort_keys=True).encode()).hexdigest()

    with vector_store.connect() as conn:
        row = conn.execute("SELECT value FROM rag_meta WHERE key = 'docs_hash'").fetchone()
        if row and row[0] == digest and not force:
            print(f"[ingest] {len(docs)} documents unchanged; skipping", flush=True)
            return 0
        print(f"[ingest] embedding {len(docs)} documents", flush=True)
        vectors = vector_store.embed_passages([f"{d['title']}\n{d['content']}" for d in docs])
        with conn.transaction():
            conn.execute("TRUNCATE rag_documents")
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO rag_documents (source, title, content, metadata, embedding) "
                    "VALUES (%s, %s, %s, %s::jsonb, %s)",
                    [(d["source"], d["title"], d["content"], json.dumps(d["metadata"]), v)
                     for d, v in zip(docs, vectors)],
                )
            conn.execute(
                "INSERT INTO rag_meta (key, value) VALUES ('docs_hash', %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", (digest,)
            )
    print(f"[ingest] loaded {len(docs)} documents", flush=True)
    return len(docs)


if __name__ == "__main__":
    ingest(force="--force" in sys.argv)
