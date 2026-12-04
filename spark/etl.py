"""Spark ETL: raw M5 CSVs -> Parquet lake (star schema + aggregates) for the agent and training.

    python spark/download.py                 # once: data/raw
    python spark/etl.py [--states CA TX WI] [--force]   # data/raw -> data/lake

Skips itself when the lake was already built from the same raw files and states
(see _etl_report.json); --force or FORCE_ETL=1 rebuilds anyway.

Steps
  1. Read the wide sales file (one row per item x store, one column per day d_1..d_1941),
     the calendar and the weekly prices, with explicit schemas (no inference pass).
  2. Reshape sales to long form (one row per item x store x day) with posexplode.
  3. Join the calendar (date, Walmart week) and the weekly shelf price; keep only days on
     which the item had a price (before an item's first price it was not on sale).
  4. Write the star schema and two aggregate tables to a staging folder, run the
     data-quality checks on what was written, and only if every check passes swap the
     tables into the lake (so a failed run never leaves the agent a half-written lake).
  5. Write _etl_report.json (row counts, checks, stage timings) for the report.

Lake layout (every table is a folder of Parquet files):
  fact_sales/state_id=../year=../   item_id, store_id, date, units, sell_price, revenue
  dim_item/      item_id, dept_id, cat_id
  dim_store/     store_id, state_id
  dim_calendar/  date, wm_yr_wk, weekday, month, year, d, event_name_1, event_type_1,
                 event_name_2, event_type_2, snap_ca, snap_tx, snap_wi
  agg_store_dept_daily/  store_id, state_id, dept_id, cat_id, date, units, revenue
  agg_state_cat_weekly/  state_id, cat_id, wm_yr_wk, week_start, days, units, revenue
  prices_weekly/ store_id, item_id, wm_yr_wk, sell_price   (incl. the 4 forecast weeks; used by
                 features.py, not shown to the agent)
forecasts/ is written by training (train.py) and is left untouched here.
"""

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

ETL_TABLES = ["fact_sales", "dim_item", "dim_store", "dim_calendar",
              "agg_store_dept_daily", "agg_state_cat_weekly", "prices_weekly"]
ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
ALL_STATES = ["CA", "TX", "WI"]

CALENDAR_SCHEMA = StructType([
    StructField("date", StringType()), StructField("wm_yr_wk", IntegerType()),
    StructField("weekday", StringType()), StructField("wday", IntegerType()),
    StructField("month", IntegerType()), StructField("year", IntegerType()),
    StructField("d", StringType()),
    StructField("event_name_1", StringType()), StructField("event_type_1", StringType()),
    StructField("event_name_2", StringType()), StructField("event_type_2", StringType()),
    StructField("snap_CA", IntegerType()), StructField("snap_TX", IntegerType()),
    StructField("snap_WI", IntegerType()),
])
PRICES_SCHEMA = StructType([
    StructField("store_id", StringType()), StructField("item_id", StringType()),
    StructField("wm_yr_wk", IntegerType()), StructField("sell_price", DoubleType()),
])


class Timer:
    def __init__(self):
        self.stages: dict[str, float] = {}

    def stage(self, name: str):
        timer = self

        class _Ctx:
            def __enter__(self):
                self.t0 = time.perf_counter()
                print(f"[etl] {name} ...", flush=True)

            def __exit__(self, *exc):
                timer.stages[name] = round(time.perf_counter() - self.t0, 1)
                if exc[0] is None:
                    print(f"[etl] {name} done in {timer.stages[name]}s", flush=True)

        return _Ctx()


def spark_session() -> SparkSession:
    spark = (
        SparkSession.builder.appName("m5-etl")
        .master(os.getenv("SPARK_MASTER", "local[*]"))
        .config("spark.driver.memory", os.getenv("SPARK_DRIVER_MEMORY", "6g"))
        .config("spark.driver.bindAddress", os.getenv("SPARK_DRIVER_BIND", "127.0.0.1"))
        .config("spark.driver.host", os.getenv("SPARK_DRIVER_HOST", "127.0.0.1"))
        .config("spark.sql.shuffle.partitions", os.getenv("SPARK_SHUFFLE_PARTITIONS", "64"))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.parquet.compression.codec", "zstd")
        .config("spark.ui.enabled", os.getenv("SPARK_UI", "false"))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def raw_fingerprint(raw_dir: str) -> dict:
    names = ["sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv"]
    return {n: os.path.getsize(os.path.join(raw_dir, n)) for n in names}


def lake_is_current(lake_dir: str, fingerprint: dict, states: list[str]) -> bool:
    try:
        with open(os.path.join(lake_dir, "_etl_report.json")) as fh:
            report = json.load(fh)
    except (OSError, ValueError):
        return False
    return (report.get("passed") is True and report.get("raw_files") == fingerprint
            and report.get("states") == states
            and all(os.path.isdir(os.path.join(lake_dir, t)) for t in ETL_TABLES))


def sales_header(raw_dir: str) -> list[str]:
    with open(os.path.join(raw_dir, "sales_train_evaluation.csv")) as f:
        header = f.readline().strip().split(",")
    days = header[len(ID_COLS):]
    expected = [f"d_{i}" for i in range(1, len(days) + 1)]
    if header[:len(ID_COLS)] != ID_COLS or days != expected:
        raise ValueError("unexpected sales file header: expected id columns then d_1..d_N")
    return header


# ---- extract ----------------------------------------------------------------------------

def read_raw(spark: SparkSession, raw_dir: str, states: list[str]):
    header = sales_header(raw_dir)
    day_cols = header[len(ID_COLS):]
    sales_schema = StructType([StructField(c, StringType()) for c in ID_COLS]
                              + [StructField(c, IntegerType()) for c in day_cols])
    wide = (spark.read.csv(os.path.join(raw_dir, "sales_train_evaluation.csv"),
                           header=True, schema=sales_schema, mode="FAILFAST")
            .where(F.col("state_id").isin(states)))
    calendar = spark.read.csv(os.path.join(raw_dir, "calendar.csv"), header=True,
                              schema=CALENDAR_SCHEMA, mode="FAILFAST")
    prices = spark.read.csv(os.path.join(raw_dir, "sell_prices.csv"), header=True,
                            schema=PRICES_SCHEMA, mode="FAILFAST")
    return wide, calendar, prices, day_cols


# ---- transform --------------------------------------------------------------------------

def dim_calendar(calendar: DataFrame) -> DataFrame:
    return calendar.select(
        F.to_date("date").alias("date"), "wm_yr_wk", "weekday", "month", "year", "d",
        "event_name_1", "event_type_1", "event_name_2", "event_type_2",
        F.col("snap_CA").alias("snap_ca"), F.col("snap_TX").alias("snap_tx"),
        F.col("snap_WI").alias("snap_wi"),
    )


def long_sales(wide: DataFrame, day_cols: list[str]) -> DataFrame:
    """Wide (one column per day) -> long (one row per item x store x day)."""
    return wide.select(
        "item_id", "store_id", "state_id",
        F.posexplode(F.array(*day_cols)).alias("pos", "units"),
    ).select("item_id", "store_id", "state_id",
             (F.col("pos") + 1).alias("d_num"), "units")


def fact_sales(long: DataFrame, cal: DataFrame, prices: DataFrame) -> DataFrame:
    days = cal.select(F.expr("CAST(substring(d, 3) AS INT)").alias("d_num"),
                      "date", "wm_yr_wk", "year")
    return (
        long.join(F.broadcast(days), "d_num")
        # inner join: a row without a weekly price is a day the item was not yet on sale
        .join(prices, ["store_id", "item_id", "wm_yr_wk"])
        .select("item_id", "store_id", "date", "units", "sell_price",
                F.round(F.col("units") * F.col("sell_price"), 2).alias("revenue"),
                "state_id", "year")
    )


def agg_store_dept_daily(fact: DataFrame, items: DataFrame) -> DataFrame:
    return (fact.join(F.broadcast(items), "item_id")
            .groupBy("store_id", "state_id", "dept_id", "cat_id", "date")
            .agg(F.sum("units").alias("units"), F.round(F.sum("revenue"), 2).alias("revenue")))


def agg_state_cat_weekly(fact: DataFrame, items: DataFrame, cal: DataFrame) -> DataFrame:
    weeks = cal.groupBy("wm_yr_wk").agg(F.min("date").alias("week_start"))
    return (fact.join(F.broadcast(items), "item_id")
            .join(F.broadcast(cal.select("date", "wm_yr_wk")), "date")
            .groupBy("state_id", "cat_id", "wm_yr_wk")
            .agg(F.countDistinct("date").alias("days"),
                 F.sum("units").alias("units"), F.round(F.sum("revenue"), 2).alias("revenue"))
            .join(F.broadcast(weeks), "wm_yr_wk")
            .select("state_id", "cat_id", "wm_yr_wk", "week_start", "days", "units", "revenue"))


# ---- data quality -----------------------------------------------------------------------

def run_checks(spark: SparkSession, stage_dir: str, wide: DataFrame, n_days: int,
               states: list[str]) -> tuple[list[dict], dict]:
    read = lambda t: spark.read.parquet(os.path.join(stage_dir, t))  # noqa: E731
    fact, items, stores = read("fact_sales"), read("dim_item"), read("dim_store")
    cal, daily, weekly = read("dim_calendar"), read("agg_store_dept_daily"), read("agg_state_cat_weekly")
    pw = read("prices_weekly")

    n_series = wide.count()
    n_items, n_stores = items.count(), stores.count()
    f = fact.agg(
        F.count("*").alias("rows"),
        F.sum("units").alias("units"), F.sum("revenue").alias("revenue"),
        F.countDistinct("date").alias("dates"), F.countDistinct("store_id").alias("stores"),
        F.min("date").alias("min_date"), F.max("date").alias("max_date"),
        F.sum(F.when(F.col("units") < 0, 1).otherwise(0)).alias("neg_units"),
        F.sum(F.when(~(F.col("sell_price") > 0), 1).otherwise(0)).alias("bad_price"),
        F.sum(F.when(F.col("item_id").isNull() | F.col("store_id").isNull()
                     | F.col("date").isNull() | F.col("units").isNull()
                     | F.col("sell_price").isNull(), 1).otherwise(0)).alias("nulls"),
    ).first().asDict()
    dup_keys = fact.groupBy("item_id", "store_id", "date").count().where("count > 1").count()
    orphan_items = fact.select("item_id").distinct().join(items, "item_id", "left_anti").count()
    orphan_stores = fact.select("store_id").distinct().join(stores, "store_id", "left_anti").count()
    cal_rows = cal.count()
    cal_span = cal.agg(F.datediff(F.max("date"), F.min("date")).alias("s")).first()["s"] + 1
    d_units, d_rev = daily.agg(F.sum("units"), F.sum("revenue")).first()
    w_units, w_rev, short_weeks = weekly.agg(
        F.sum("units"), F.sum("revenue"),
        F.sum(F.when(F.col("days") < 7, 1).otherwise(0))).first()
    n_daily = daily.count()
    p = pw.agg(F.count("*").alias("rows"),
               F.sum(F.when(~(F.col("sell_price") > 0), 1).otherwise(0)).alias("bad"),
               F.max("wm_yr_wk").alias("last_wk")).first()
    p_dups = pw.groupBy("store_id", "item_id", "wm_yr_wk").count().where("count > 1").count()
    cal_last_wk = cal.agg(F.max("wm_yr_wk")).first()[0]

    long_rows = n_series * n_days
    tol = lambda n: 0.005 * n + 0.01  # noqa: E731  (each group sum is rounded to cents)
    checks = [
        ("every item is listed in every store (full panel)", n_series == n_items * n_stores,
         f"{n_series:,} series = {n_items:,} items x {n_stores} stores"),
        ("every state requested is present", stores.select("state_id").distinct().count() == len(states),
         f"states: {sorted(states)}"),
        ("calendar has one row per day, no gaps", cal_rows == cal_span, f"{cal_rows:,} days"),
        ("calendar covers every sales day", cal_rows >= n_days, f"{n_days:,} sales days"),
        ("no nulls in fact keys, units or price", f["nulls"] == 0, f"{f['nulls']} nulls"),
        ("no negative units", f["neg_units"] == 0, f"{f['neg_units']} rows"),
        ("every price is positive", f["bad_price"] == 0, f"{f['bad_price']} rows"),
        ("one row per item x store x date", dup_keys == 0, f"{dup_keys} duplicate keys"),
        ("every fact item and store is in its dimension", orphan_items + orphan_stores == 0,
         f"{orphan_items} items, {orphan_stores} stores missing"),
        ("every sales day has sales", f["dates"] == n_days, f"{f['dates']:,} of {n_days:,} days"),
        ("every store has sales", f["stores"] == n_stores, f"{f['stores']} of {n_stores} stores"),
        ("daily aggregate units match fact", d_units == f["units"], f"{d_units:,} units"),
        ("weekly aggregate units match fact", w_units == f["units"], f"{w_units:,} units"),
        ("daily aggregate revenue matches fact", abs(d_rev - f["revenue"]) <= tol(n_daily),
         f"{d_rev:,.2f} vs {f['revenue']:,.2f}"),
        ("weekly aggregate revenue matches fact", abs(w_rev - f["revenue"]) <= tol(n_daily),
         f"{w_rev:,.2f} vs {f['revenue']:,.2f}"),
        ("weekly prices are positive and unique", p["bad"] == 0 and p_dups == 0,
         f"{p['rows']:,} prices, {p['bad']} non-positive, {p_dups} duplicate keys"),
        ("weekly prices cover the forecast horizon", p["last_wk"] == cal_last_wk,
         f"last price week {p['last_wk']}, last calendar week {cal_last_wk}"),
    ]
    results = [{"check": c, "passed": bool(ok), "detail": d} for c, ok, d in checks]
    counts = {
        "series": n_series, "items": n_items, "stores": n_stores, "sales_days": n_days,
        "calendar_days": cal_rows, "long_rows": long_rows, "fact_rows": f["rows"],
        "rows_dropped_no_price": long_rows - f["rows"],
        "agg_store_dept_daily_rows": n_daily, "agg_state_cat_weekly_rows": weekly.count(),
        "partial_weeks": short_weeks, "prices_weekly_rows": p["rows"],
        "date_range": [str(f["min_date"]), str(f["max_date"])],
        "total_units": f["units"], "total_revenue": round(f["revenue"], 2),
    }
    return results, counts


# ---- load -------------------------------------------------------------------------------

def swap_into_lake(stage_dir: str, lake_dir: str, run_id: str) -> None:
    """Move each staged table into the lake, replacing the previous version."""
    for table in ETL_TABLES:
        dst = os.path.join(lake_dir, table)
        old = os.path.join(lake_dir, f".old-{table}-{run_id}")
        if os.path.exists(dst):
            os.replace(dst, old)
        os.replace(os.path.join(stage_dir, table), dst)
        shutil.rmtree(old, ignore_errors=True)
    shutil.rmtree(stage_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="M5 raw CSVs -> Parquet lake")
    ap.add_argument("--raw-dir", default=os.getenv("RAW_DIR", "data/raw"))
    ap.add_argument("--lake-dir", default=os.getenv("LAKE_DIR", "data/lake"))
    ap.add_argument("--states", nargs="+", default=ALL_STATES, choices=ALL_STATES,
                    help="limit to some states (used for the scalability runs)")
    ap.add_argument("--force", action="store_true", default=os.getenv("FORCE_ETL") == "1",
                    help="rebuild even if the lake is current")
    args = ap.parse_args()
    states = sorted(set(args.states))
    fingerprint = raw_fingerprint(args.raw_dir)
    if not args.force and lake_is_current(args.lake_dir, fingerprint, states):
        print(f"[etl] lake in {args.lake_dir} is current (same raw files and states); skipping. "
              "Use --force to rebuild.")
        return 0

    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stage_dir = os.path.join(args.lake_dir, f".staging-{run_id}")
    os.makedirs(stage_dir)  # also creates the lake folder on a first run
    timer, t_start = Timer(), time.perf_counter()
    write = lambda df, t, **kw: df.write.mode("overwrite").parquet(os.path.join(stage_dir, t), **kw)  # noqa: E731

    with timer.stage("start spark"):
        spark = spark_session()
    print(f"[etl] spark {spark.version}, states {states}, run {run_id}")

    with timer.stage("read raw csv"):
        wide, calendar, prices, day_cols = read_raw(spark, args.raw_dir, states)
        cal = dim_calendar(calendar).cache()

    with timer.stage("write dimensions"):
        items = wide.select("item_id", "dept_id", "cat_id").distinct()
        write(items.coalesce(1), "dim_item")
        write(wide.select("store_id", "state_id").distinct().coalesce(1), "dim_store")
        write(cal.coalesce(1), "dim_calendar")
        items = spark.read.parquet(os.path.join(stage_dir, "dim_item")).cache()

    with timer.stage("reshape, join and write fact_sales"):
        fact = fact_sales(long_sales(wide, day_cols), cal, prices)
        write(fact.repartition("state_id", "year"), "fact_sales", partitionBy=["state_id", "year"])

    with timer.stage("write aggregates"):
        staged_fact = spark.read.parquet(os.path.join(stage_dir, "fact_sales"))
        write(agg_store_dept_daily(staged_fact, items).coalesce(1), "agg_store_dept_daily")
        write(agg_state_cat_weekly(staged_fact, items, cal).coalesce(1), "agg_state_cat_weekly")
        write(prices.where(F.substring("store_id", 1, 2).isin(states)).coalesce(1), "prices_weekly")

    with timer.stage("data-quality checks"):
        checks, counts = run_checks(spark, stage_dir, wide, len(day_cols), states)
    for c in checks:
        print(f"[dq] {'PASS' if c['passed'] else 'FAIL'}  {c['check']}  ({c['detail']})")
    passed = all(c["passed"] for c in checks)

    report = {
        "run_id": run_id, "spark_version": spark.version, "states": states,
        "raw_files": fingerprint,
        "master": spark.sparkContext.master, "passed": passed,
        "counts": counts, "checks": checks, "stage_seconds": timer.stages,
        "total_seconds": round(time.perf_counter() - t_start, 1),
    }
    spark.stop()

    if not passed:
        report_path = os.path.join(stage_dir, "_etl_report.json")
        with open(report_path, "w") as fh:
            json.dump(report, fh, indent=2, default=str)
        print(f"[etl] data-quality checks failed; lake unchanged. Staged output and report: {stage_dir}",
              file=sys.stderr)
        return 1

    swap_into_lake(stage_dir, args.lake_dir, run_id)
    with open(os.path.join(args.lake_dir, "_etl_report.json"), "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    print(f"[etl] lake updated in {args.lake_dir} ({counts['fact_rows']:,} fact rows, "
          f"{report['total_seconds']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
