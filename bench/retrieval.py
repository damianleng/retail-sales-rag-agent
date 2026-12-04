"""Retrieval quality: does pgvector return the right reference document?

    python bench/retrieval.py            # ~1 min, no Claude calls

Needs the db container with the documents loaded (the agent ingests them at start-up) and
the agent's Python packages (fastembed, psycopg, pgvector). It calls the agent's own
vector_store.search, so it measures exactly what retrieve_context sees.

Each test query is phrased the way a user would ask, without copying the document title.
Two passes:
  open      no filter (the hard case: 228 documents, 180 of them per-store summaries)
  filtered  with the doc_type filter the agent can pass (metric, event, schema, ...)

Metrics per pass and per doc_type: hit@1, recall@4 (k=4 is what the agent retrieves),
MRR@4 and median search latency (embedding + vector search).

Output: bench/results/retrieval.json and retrieval.md.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "bench" / "results"
K = 4

# (query, expected document title, doc_type)
CASES = [
    ("How is the increase in sales on food stamp benefit days calculated?", "SNAP lift", "metric"),
    ("How do I compare a period with the same period one year earlier?", "Year-over-year (YoY) change", "metric"),
    ("How do you measure how much a holiday changed demand?", "Event effect", "metric"),
    ("When someone says sales, do they mean units or dollars?", "Revenue", "metric"),
    ("How should I compare two periods that have a different number of days?", "Average daily units", "metric"),
    ("How do I get a store's portion of its state's total?", "Share", "metric"),
    ("How much did an item's shelf price go up from one week to the next?", "Price change", "metric"),
    ("What do RMSE and MAE mean for the demand forecasts?", "Forecast accuracy terms", "metric"),
    ("Where does this data come from and what license is it under?", "Source", "dataset"),
    ("How many stores and products are covered, and over which dates?", "Coverage", "dataset"),
    ("Can I see product names or profit margins?", "Caveats", "dataset"),
    ("Which table has weekly totals by state and category?", "agg_state_cat_weekly", "schema"),
    ("Which table has daily revenue per store and department?", "agg_store_dept_daily", "schema"),
    ("Where are the holidays and the SNAP flags stored?", "dim_calendar", "schema"),
    ("Which table maps each item to its department and category?", "dim_item", "schema"),
    ("Which state is each store located in?", "dim_store", "schema"),
    ("Where are the daily units and prices for each item?", "fact_sales", "schema"),
    ("Which table holds the predicted units for future days?", "forecasts", "schema"),
    ("When was the Super Bowl played in 2014?", "Event: SuperBowl", "event"),
    ("What dates was Thanksgiving?", "Event: Thanksgiving", "event"),
    ("When was Easter in 2015?", "Event: Easter", "event"),
    ("When does Ramadan begin each year?", "Event: Ramadan starts", "event"),
    ("Which days were the Fourth of July?", "Event: IndependenceDay", "event"),
    ("When was Labor Day in 2013?", "Event: LaborDay", "event"),
    ("What date was Mother's Day in 2016?", "Event: Mother's day", "event"),
    ("When did the NBA Finals start in 2015?", "Event: NBAFinalsStart", "event"),
    ("Is Cinco de Mayo in the calendar?", "Event: Cinco De Mayo", "event"),
    ("How much FOODS revenue did store CA_3 make in 2015?", "CA_3 FOODS 2015 summary", "summary"),
    ("How many hobby units did TX_2 sell in 2013?", "TX_2 HOBBIES 2013 summary", "summary"),
    ("What were WI_1's household sales in 2016?", "WI_1 HOUSEHOLD 2016 summary", "summary"),
]


def evaluate(search, filtered: bool) -> dict:
    rows = []
    for query, expected, doc_type in CASES:
        t0 = time.perf_counter()
        hits = search(query, k=K, doc_type=doc_type if filtered else None)
        ms = (time.perf_counter() - t0) * 1000
        titles = [h["title"] for h in hits]
        rank = titles.index(expected) + 1 if expected in titles else None
        rows.append({"query": query, "expected": expected, "doc_type": doc_type, "rank": rank,
                     "top": titles, "ms": round(ms, 1)})
    return rows


def metrics(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "n": n,
        "hit_at_1": round(sum(r["rank"] == 1 for r in rows) / n, 3),
        f"recall_at_{K}": round(sum(r["rank"] is not None for r in rows) / n, 3),
        f"mrr_at_{K}": round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 3),
        "median_ms": round(statistics.median(r["ms"] for r in rows), 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="pgvector retrieval benchmark")
    ap.add_argument("--pg-host", default="127.0.0.1")
    ap.add_argument("--pg-port", default=os.getenv("POSTGRES_HOST_PORT", "5434"))
    args = ap.parse_args()
    # Set before the agent's config loads .env (load_dotenv never overrides existing values),
    # so the in-Docker host name "db" is replaced by the published port.
    os.environ["POSTGRES_HOST"], os.environ["POSTGRES_PORT"] = args.pg_host, str(args.pg_port)
    sys.path.insert(0, str(ROOT / "agent"))
    import vector_store

    with vector_store.connect() as conn:
        titles = {t for (t,) in conn.execute("SELECT title FROM rag_documents").fetchall()}
    missing = sorted({e for _, e, _ in CASES} - titles)
    if missing:
        print(f"[retrieval] expected documents not in rag_documents: {missing}. "
              "Start the agent once so it ingests the documents.", file=sys.stderr)
        return 2
    vector_store.search("warm-up", k=1)   # load the embedding model outside the timings

    report = {"documents": len(titles), "k": K, "passes": {}}
    md = ["## Retrieval (pgvector, top-4)", "", f"{len(CASES)} test queries, {len(titles)} documents.", "",
          f"| Pass | doc_type | Queries | Hit@1 | Recall@{K} | MRR@{K} | Median ms |", "|---" * 7 + "|"]
    for name, filtered in (("open", False), ("filtered", True)):
        rows = evaluate(vector_store.search, filtered)
        by_type = {t: metrics([r for r in rows if r["doc_type"] == t])
                   for t in sorted({r["doc_type"] for r in rows})}
        report["passes"][name] = {"overall": metrics(rows), "by_doc_type": by_type, "cases": rows}
        for label, m in [("all", metrics(rows)), *by_type.items()]:
            md.append(f"| {name} | {label} | {m['n']} | {m['hit_at_1']} | {m[f'recall_at_{K}']} | "
                      f"{m[f'mrr_at_{K}']} | {m['median_ms']} |")
    misses = [r for r in report["passes"]["open"]["cases"] if r["rank"] is None]
    if misses:
        md += ["", "Missed in the open pass (expected -> what came back):", ""]
        md += [f"- {r['query']} -> expected *{r['expected']}*, got {', '.join(r['top'])}" for r in misses]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "retrieval.json").write_text(json.dumps(report, indent=2))
    (OUT / "retrieval.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
