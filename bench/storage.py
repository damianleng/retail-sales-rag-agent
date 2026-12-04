"""Storage: DuckDB over the Parquet lake vs the same tables in PostgreSQL 16.

    python bench/storage.py              # 3 runs per query, 60 s Postgres timeout, ~12-15 min
    python bench/storage.py --full       # 6 runs per query, 300 s timeout, ~20-30 min
    python bench/storage.py --keep       # leave the Postgres copy for later re-runs
    python bench/storage.py --skip-load  # re-use a copy left by --keep

Needs the db container (docker compose up -d db) and ~8 GB of free disk. Postgres credentials
come from the environment or the project's .env; host and port default to the container's
published port (127.0.0.1:5434), not the in-Docker host name.

Steps
  1. Copy fact_sales (46.9M rows), dim_item and dim_calendar into Postgres tables bench_*,
     one state/year partition at a time through a temporary CSV. The tables are UNLOGGED
     (no write-ahead log) to save disk; this makes the load faster, not the queries.
  2. Build B-tree indexes on (store_id, date), (item_id, store_id) and (date); ANALYZE.
  3. Run 10 analysis queries on both systems: first run + (runs-1) warm runs each, with a
     statement timeout on Postgres. Check that both systems return the same answer.
  4. Record load time, sizes on disk (raw CSV, Parquet, Postgres table + indexes) and query
     times; drop the Postgres tables unless --keep.

Both sides query the same row-level fact table. Postgres runs with the image defaults
(including up to 2 parallel workers per query); DuckDB uses all cores.

Output: bench/results/storage.json and storage.md.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

import duckdb
import psycopg
from psycopg import errors

ROOT = Path(__file__).resolve().parent.parent
LAKE = ROOT / "data" / "lake"
OUT = ROOT / "bench" / "results"
WORK = ROOT / "bench" / ".work"
PG_TYPES = {"VARCHAR": "text", "DATE": "date", "INTEGER": "integer", "BIGINT": "bigint",
            "DOUBLE": "double precision", "FLOAT": "real", "SMALLINT": "smallint", "BOOLEAN": "boolean"}

# {f} fact table, {i} dim_item, {c} dim_calendar. Standard SQL that runs unchanged on both.
QUERIES = [
    ("Total revenue, one year",
     "SELECT ROUND(SUM(revenue)::numeric, 2) FROM {f} WHERE year = 2015"),
    ("Units by state, one year",
     "SELECT state_id, SUM(units) FROM {f} WHERE year = 2014 GROUP BY state_id ORDER BY state_id"),
    ("One store, one day (point lookup)",
     "SELECT SUM(units) FROM {f} WHERE store_id = 'TX_2' AND date = DATE '2015-07-04'"),
    ("One item's daily history in one store",
     "SELECT COUNT(*), SUM(units) FROM {f} WHERE item_id = 'FOODS_3_090' AND store_id = 'CA_3'"),
    ("Monthly revenue per store, one year",
     "SELECT store_id, EXTRACT(MONTH FROM date) AS m, ROUND(SUM(revenue)::numeric, 2) FROM {f} "
     "WHERE year = 2015 GROUP BY 1, 2 ORDER BY 1, 2"),
    ("Top 5 departments in a state (join)",
     "SELECT i.dept_id, ROUND(SUM(f.revenue)::numeric, 2) AS r FROM {f} f JOIN {i} i USING (item_id) "
     "WHERE f.state_id = 'CA' AND f.year = 2015 GROUP BY 1 ORDER BY r DESC LIMIT 5"),
    ("Weekly category units in a state (join)",
     "SELECT c.wm_yr_wk, SUM(f.units) FROM {f} f JOIN {i} i USING (item_id) JOIN {c} c USING (date) "
     "WHERE f.state_id = 'WI' AND i.cat_id = 'HOBBIES' AND f.year = 2016 GROUP BY 1 ORDER BY 1"),
    ("SNAP lift, whole history (two-level aggregate)",
     "WITH d AS (SELECT f.date, SUM(f.units) AS u, MAX(c.snap_wi) AS snap FROM {f} f "
     "JOIN {i} i USING (item_id) JOIN {c} c USING (date) WHERE f.state_id = 'WI' AND i.cat_id = 'FOODS' "
     "GROUP BY f.date) SELECT ROUND(((AVG(u) FILTER (WHERE snap = 1) - AVG(u) FILTER (WHERE snap = 0)) "
     "/ AVG(u) FILTER (WHERE snap = 0) * 100)::numeric, 2) FROM d"),
    ("Largest single item-day sale, one year (sort)",
     "SELECT item_id, store_id, date, units FROM {f} WHERE year = 2015 "
     "ORDER BY units DESC, item_id, store_id LIMIT 1"),
    ("Items with zero sales in a month at one store",
     "SELECT COUNT(*) FROM (SELECT item_id FROM {f} WHERE store_id = 'WI_3' AND date BETWEEN "
     "DATE '2016-04-01' AND DATE '2016-04-30' GROUP BY item_id HAVING SUM(units) = 0) z"),
]


def dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def pg_connect(args) -> psycopg.Connection:
    if not (os.getenv("POSTGRES_USER") and os.getenv("POSTGRES_PASSWORD")):
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")   # only fills variables not already set
    return psycopg.connect(host=args.pg_host, port=args.pg_port, dbname=os.getenv("POSTGRES_DB", "sales"),
                           user=os.getenv("POSTGRES_USER", "sales"),
                           password=os.getenv("POSTGRES_PASSWORD", "sales"), autocommit=True)


def duck() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"CREATE VIEW fact_sales AS SELECT * FROM read_parquet('{LAKE}/fact_sales/**/*.parquet', "
                "hive_partitioning = true)")
    con.execute(f"CREATE VIEW dim_item AS SELECT * FROM read_parquet('{LAKE}/dim_item/*.parquet')")
    con.execute(f"CREATE VIEW dim_calendar AS SELECT * FROM read_parquet('{LAKE}/dim_calendar/*.parquet')")
    return con


def create_like(pg, con, src: str, dst: str) -> list[str]:
    cols = con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()
    pg.execute(f"DROP TABLE IF EXISTS {dst}")
    pg.execute(f"CREATE UNLOGGED TABLE {dst} ("
               + ", ".join(f'"{n}" {PG_TYPES[t]}' for n, t, *_ in cols) + ")")
    return [n for n, *_ in cols]


def copy_csv(pg, con, select: str, dst: str, cols: list[str]) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    tmp = WORK / "chunk.csv"
    con.execute(f"COPY ({select}) TO '{tmp}' (FORMAT csv, HEADER false)")
    collist = ", ".join(f'"{c}"' for c in cols)
    with pg.cursor() as cur, cur.copy(f"COPY {dst} ({collist}) FROM STDIN (FORMAT csv)") as cp, tmp.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            cp.write(chunk)
    tmp.unlink()


def load(pg, con) -> dict:
    t = {}
    t0 = time.perf_counter()
    for src, dst in (("dim_item", "bench_dim_item"), ("dim_calendar", "bench_dim_calendar")):
        copy_csv(pg, con, f"SELECT * FROM {src}", dst, create_like(pg, con, src, dst))
    cols = create_like(pg, con, "fact_sales", "bench_fact_sales")
    parts = con.execute("SELECT DISTINCT state_id, year FROM fact_sales ORDER BY 1, 2").fetchall()
    for n, (state, year) in enumerate(parts, 1):
        copy_csv(pg, con, f"SELECT {', '.join(cols)} FROM fact_sales WHERE state_id = '{state}' "
                          f"AND year = {year}", "bench_fact_sales", cols)
        print(f"[storage]   copied {state} {year} ({n}/{len(parts)})", flush=True)
    t["load_seconds"] = round(time.perf_counter() - t0, 1)
    t0 = time.perf_counter()
    pg.execute("CREATE INDEX ON bench_fact_sales (store_id, date)")
    pg.execute("CREATE INDEX ON bench_fact_sales (item_id, store_id)")
    pg.execute("CREATE INDEX ON bench_fact_sales (date)")
    pg.execute("CREATE INDEX ON bench_dim_item (item_id)")
    pg.execute("CREATE INDEX ON bench_dim_calendar (date)")
    t["index_seconds"] = round(time.perf_counter() - t0, 1)
    t0 = time.perf_counter()
    pg.execute("VACUUM ANALYZE bench_fact_sales")
    pg.execute("ANALYZE bench_dim_item")
    pg.execute("ANALYZE bench_dim_calendar")
    t["analyze_seconds"] = round(time.perf_counter() - t0, 1)
    return t


def timed(fn, runs: int):
    times, result = [], None
    for _ in range(runs):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return times, result


def norm(rows) -> list:
    """Round numbers so the two engines' answers compare equal."""
    return [tuple(round(float(v), 2) if isinstance(v, (int, float)) or type(v).__name__ == "Decimal"
                  else str(v) for v in r) for r in rows]


def main() -> int:
    ap = argparse.ArgumentParser(description="DuckDB on Parquet vs PostgreSQL")
    ap.add_argument("--full", action="store_true", help="6 runs per query, 300 s timeout")
    ap.add_argument("--keep", action="store_true", help="keep the Postgres tables afterwards")
    ap.add_argument("--skip-load", action="store_true", help="re-use tables left by --keep")
    ap.add_argument("--pg-host", default="127.0.0.1")
    ap.add_argument("--pg-port", type=int, default=int(os.getenv("POSTGRES_HOST_PORT", "5434")))
    args = ap.parse_args()
    runs, timeout = (6, 300) if args.full else (3, 60)

    free_gb = shutil.disk_usage(ROOT).free / 1e9
    if not args.skip_load and free_gb < 8:
        print(f"[storage] only {free_gb:.1f} GB free; the Postgres copy needs ~8 GB.", file=sys.stderr)
        return 2

    con, pg = duck(), pg_connect(args)
    report = {"runs_per_query": runs, "pg_timeout_s": timeout,
              "pg_version": pg.execute("SHOW server_version").fetchone()[0],
              "duckdb_version": duckdb.__version__,
              "fact_rows": con.execute("SELECT COUNT(*) FROM fact_sales").fetchone()[0]}
    if args.skip_load:
        print("[storage] re-using existing bench_* tables")
    else:
        print(f"[storage] copying {report['fact_rows']:,} rows into Postgres ...", flush=True)
        report.update(load(pg, con))
        print(f"[storage] load {report['load_seconds']}s, indexes {report['index_seconds']}s, "
              f"analyze {report['analyze_seconds']}s", flush=True)

    size = lambda q: pg.execute(q).fetchone()[0]  # noqa: E731
    report["sizes_bytes"] = {
        "raw_csv": dir_bytes(ROOT / "data" / "raw"),
        "parquet_fact_sales": dir_bytes(LAKE / "fact_sales"),
        "postgres_fact_table": size("SELECT pg_table_size('bench_fact_sales')"),
        "postgres_fact_indexes": size("SELECT pg_indexes_size('bench_fact_sales')"),
    }

    pg.execute(f"SET statement_timeout = '{timeout}s'")
    names = {"f": "bench_fact_sales", "i": "bench_dim_item", "c": "bench_dim_calendar"}
    duck_names = {"f": "fact_sales", "i": "dim_item", "c": "dim_calendar"}
    report["queries"] = []
    for n, (label, sql) in enumerate(QUERIES, 1):
        dq, pq = sql.format(**duck_names), sql.format(**names)
        d_times, d_rows = timed(lambda: con.execute(dq).fetchall(), runs)
        try:
            p_times, p_rows = timed(lambda: pg.execute(pq).fetchall(), runs)
        except errors.QueryCanceled:
            p_times, p_rows = None, None
        entry = {
            "query": label, "sql": sql,
            "duckdb_first_s": round(d_times[0], 4), "duckdb_warm_s": round(statistics.median(d_times[1:] or d_times), 4),
            "postgres_first_s": round(p_times[0], 4) if p_times else None,
            "postgres_warm_s": round(statistics.median(p_times[1:] or p_times), 4) if p_times else None,
            "same_answer": norm(d_rows) == norm(p_rows) if p_rows is not None else None,
        }
        if entry["postgres_warm_s"]:
            ratio = entry["postgres_warm_s"] / entry["duckdb_warm_s"]
            entry["speedup"] = round(ratio, 1) if ratio >= 1 else round(ratio, 3)   # < 1: Postgres faster
        report["queries"].append(entry)
        pg_txt = f"{entry['postgres_warm_s']}s" if p_times else f"> {timeout}s (stopped)"
        print(f"[storage] {n:2}. {label:48} duckdb {entry['duckdb_warm_s']}s | postgres {pg_txt}"
              + ("" if entry["same_answer"] in (True, None) else "  ANSWERS DIFFER"), flush=True)

    if not args.keep:
        for t in names.values():
            pg.execute(f"DROP TABLE IF EXISTS {t}")
        print("[storage] dropped the bench_* tables (use --keep to leave them)")
    (WORK / "chunk.csv").unlink(missing_ok=True)

    gb = lambda b: f"{b / 1e9:.2f} GB"  # noqa: E731
    s = report["sizes_bytes"]
    md = ["## Storage: DuckDB on Parquet vs PostgreSQL", "",
          f"{report['fact_rows']:,} fact rows. DuckDB {report['duckdb_version']}, PostgreSQL "
          f"{report['pg_version']}. Warm = median of {runs - 1} repeat runs.", "",
          "| | Size on disk |", "|---|---|",
          f"| Raw CSV (3 files) | {gb(s['raw_csv'])} |", f"| Parquet fact_sales | {gb(s['parquet_fact_sales'])} |",
          f"| Postgres fact table | {gb(s['postgres_fact_table'])} |",
          f"| Postgres indexes | {gb(s['postgres_fact_indexes'])} |", ""]
    if "load_seconds" in report:
        md += [f"Postgres load {report['load_seconds']} s, indexes {report['index_seconds']} s, "
               f"VACUUM ANALYZE {report['analyze_seconds']} s.", ""]
    md += ["| Query | DuckDB first s | DuckDB warm s | Postgres first s | Postgres warm s | Postgres / DuckDB | Same answer |",
           "|---" * 7 + "|"]
    for q in report["queries"]:
        pf = q["postgres_first_s"] if q["postgres_first_s"] is not None else f"> {timeout}"
        pw = q["postgres_warm_s"] if q["postgres_warm_s"] is not None else f"> {timeout}"
        md.append(f"| {q['query']} | {q['duckdb_first_s']} | {q['duckdb_warm_s']} | {pf} | {pw} | "
                  f"{str(q.get('speedup', '-')) + 'x' if 'speedup' in q else '-'} | {q['same_answer']} |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "storage.json").write_text(json.dumps(report, indent=2, default=str))
    (OUT / "storage.md").write_text("\n".join(md) + "\n")
    print("\n" + "\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
