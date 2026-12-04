"""Spark feature job: lake -> feature table for the MLlib demand-forecasting models.

    python spark/features.py [--train-days 365] [--force]

One row per item x store x day, with a time-based split (M5's own layout, 28-day horizon):
  train   TRAIN_DAYS days ending before validation          (fit the models)
  valid   the 28 days before test, 2016-03-28..2016-04-24    (compare models, tune with Hyperopt)
  test    the last 28 days of data, 2016-04-25..2016-05-22   (final, untouched score)
  future  2016-05-23..2016-06-19, no units yet               (the forecasts the agent serves)

Every lag and rolling feature looks at least 28 days back (HORIZON), so a row 28 days ahead
only uses sales that are known when the forecast is made: one model covers the whole horizon
without feeding predictions back in, and no feature leaks the target.

Output: data/features/split=<split>/ (Parquet) and data/features/_features_report.json.
The run is logged to MLflow (experiment "m5-forecasting", run name "features") when the
tracking server is reachable.
"""

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from etl import Timer, spark_session

HORIZON = 28
LAGS = [28, 35, 42]                 # same weekday, 4-6 weeks back
ROLL_MEANS = [7, 28, 90]            # mean units over the N days ending HORIZON days back
ROLL_STD = 28
LOOKBACK = HORIZON + max(max(ROLL_MEANS), ROLL_STD, max(LAGS) - HORIZON + 1)
START = dt.date(2011, 1, 29)        # d_1

CATEGORICAL = ["state_id", "store_id", "cat_id", "dept_id", "event_type"]
NUMERIC = ([f"lag_{k}" for k in LAGS] + [f"rmean_{n}" for n in ROLL_MEANS] + [f"rstd_{ROLL_STD}"]
           + ["sell_price", "price_norm", "price_change", "days_on_sale",
              "wday", "mday", "month", "is_weekend", "has_event", "snap"])


def day_index(col: str = "date"):
    return F.datediff(F.col(col), F.lit(START)) + 1   # d_1 = 2011-01-29


def split_bounds(last_day: int, train_days: int) -> dict:
    test_start = last_day - HORIZON + 1
    valid_start = test_start - HORIZON
    train_start = valid_start - train_days
    return {"train": (train_start, valid_start - 1), "valid": (valid_start, test_start - 1),
            "test": (test_start, last_day), "future": (last_day + 1, last_day + HORIZON)}


def to_date(d: int) -> str:
    return str(START + dt.timedelta(days=d - 1))


def build(spark: SparkSession, lake: str, bounds: dict) -> DataFrame:
    read = lambda t: spark.read.parquet(os.path.join(lake, t))  # noqa: E731
    cal = read("dim_calendar").withColumn("d_num", day_index())
    items = read("dim_item")
    prices = read("prices_weekly")
    first_day = bounds["train"][0] - LOOKBACK
    fut_lo, fut_hi = bounds["future"]

    # price features per item x store x week (the shelf price is known ahead, so no leakage)
    s = Window.partitionBy("store_id", "item_id")
    prices = (prices
              .withColumn("price_norm", F.col("sell_price") / F.max("sell_price").over(s))
              .withColumn("price_change", F.col("sell_price") /
                          F.lag("sell_price").over(s.orderBy("wm_yr_wk")) - 1)
              .withColumn("first_wk", F.min("wm_yr_wk").over(s)))
    week_start = cal.groupBy("wm_yr_wk").agg(F.min("d_num").alias("wk_first_day"))

    history = (read("fact_sales")
               .withColumn("d_num", day_index())
               .where(F.col("d_num") >= first_day)
               .select("item_id", "store_id", "d_num", F.col("units").cast("double")))
    # future days: every item x store with a price in that week, units unknown
    future = (prices.join(F.broadcast(cal.where(F.col("d_num").between(fut_lo, fut_hi))
                                      .select("wm_yr_wk", "d_num")), "wm_yr_wk")
              .select("item_id", "store_id", "d_num", F.lit(None).cast("double").alias("units")))
    rows = history.unionByName(future)

    w = Window.partitionBy("item_id", "store_id").orderBy("d_num")
    frame = lambda lo, hi: w.rangeBetween(-lo, -hi)  # noqa: E731  (days back, inclusive)
    for k in LAGS:
        rows = rows.withColumn(f"lag_{k}", F.max("units").over(frame(k, k)))
    for n in ROLL_MEANS:
        rows = rows.withColumn(f"rmean_{n}", F.avg("units").over(frame(HORIZON + n - 1, HORIZON)))
    rows = rows.withColumn(f"rstd_{ROLL_STD}",
                           F.stddev_samp("units").over(frame(HORIZON + ROLL_STD - 1, HORIZON)))

    split = (F.when(F.col("d_num") >= fut_lo, "future")
             .when(F.col("d_num") >= bounds["test"][0], "test")
             .when(F.col("d_num") >= bounds["valid"][0], "valid")
             .otherwise("train"))
    cal_cols = cal.select(
        "d_num", "date", "wm_yr_wk", "month",
        F.dayofweek("date").alias("wday"), F.dayofmonth("date").alias("mday"),
        F.dayofweek("date").isin(1, 7).cast("int").alias("is_weekend"),
        F.col("event_name_1").isNotNull().cast("int").alias("has_event"),
        F.coalesce("event_type_1", F.lit("none")).alias("event_type"),
        "snap_ca", "snap_tx", "snap_wi")

    out = (rows.where(F.col("d_num") >= bounds["train"][0])
           .join(F.broadcast(cal_cols), "d_num")
           .join(prices.select("store_id", "item_id", "wm_yr_wk", "sell_price", "price_norm",
                               "price_change", "first_wk"), ["store_id", "item_id", "wm_yr_wk"])
           .join(F.broadcast(week_start.withColumnRenamed("wm_yr_wk", "first_wk")), "first_wk")
           .join(F.broadcast(items), "item_id")
           .withColumn("state_id", F.substring("store_id", 1, 2))
           .withColumn("snap", F.when(F.col("state_id") == "CA", F.col("snap_ca"))
                       .when(F.col("state_id") == "TX", F.col("snap_tx")).otherwise(F.col("snap_wi")))
           .withColumn("days_on_sale", F.col("d_num") - F.col("wk_first_day"))
           .withColumn("split", split))
    # store_id is both a key and a categorical feature (it is in CATEGORICAL)
    return out.select("item_id", "date", "d_num", "units", *CATEGORICAL, *NUMERIC, "split")


def mlflow_log(report: dict, report_path: str) -> str:
    """Log the feature run to MLflow; return a status message (never fails the job)."""
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        return "MLflow not configured (MLFLOW_TRACKING_URI unset); not logged"
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
    try:
        import mlflow
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT", "m5-forecasting"))
        with mlflow.start_run(run_name="features", tags={"stage": "features"}) as run:
            mlflow.log_params({"horizon": HORIZON, "train_days": report["train_days"],
                               "lags": LAGS, "rolling_means": ROLL_MEANS, "rolling_std": ROLL_STD,
                               "lake_etl_run": report["lake_etl_run"],
                               "n_features": len(CATEGORICAL) + len(NUMERIC)})
            mlflow.log_metrics({f"rows_{k}": v for k, v in report["rows"].items()}
                               | {"seconds": report["total_seconds"]})
            mlflow.log_artifact(report_path)
        return f"logged to MLflow run {run.info.run_id}"
    except Exception as exc:  # the feature table is still valid without the log entry
        return f"MLflow logging failed ({type(exc).__name__}: {exc}); feature table is unaffected"


def main() -> int:
    ap = argparse.ArgumentParser(description="lake -> feature table")
    ap.add_argument("--lake-dir", default=os.getenv("LAKE_DIR", "data/lake"))
    ap.add_argument("--out-dir", default=os.getenv("FEATURES_DIR", "data/features"))
    ap.add_argument("--train-days", type=int, default=int(os.getenv("TRAIN_DAYS", "365")))
    ap.add_argument("--force", action="store_true", default=os.getenv("FORCE_FEATURES") == "1")
    args = ap.parse_args()

    with open(os.path.join(args.lake_dir, "_etl_report.json")) as fh:
        etl_run = json.load(fh)["run_id"]
    report_path = os.path.join(args.out_dir, "_features_report.json")
    if not args.force and os.path.exists(report_path):
        with open(report_path) as fh:
            old = json.load(fh)
        if old.get("lake_etl_run") == etl_run and old.get("train_days") == args.train_days:
            print(f"[features] {args.out_dir} is current (lake run {etl_run}, "
                  f"{args.train_days} train days); skipping. Use --force to rebuild.")
            return 0

    timer, t0 = Timer(), time.perf_counter()
    with timer.stage("start spark"):
        spark = spark_session()
    last_day = (spark.read.parquet(os.path.join(args.lake_dir, "fact_sales"))
                .agg(F.max(day_index())).first()[0])
    bounds = split_bounds(last_day, args.train_days)
    for name, (lo, hi) in bounds.items():
        print(f"[features] {name:6} d_{lo}..d_{hi}  {to_date(lo)}..{to_date(hi)}")

    tmp = args.out_dir.rstrip("/") + ".tmp"
    with timer.stage("build and write features"):
        (build(spark, args.lake_dir, bounds)
         .repartition("split").write.mode("overwrite").partitionBy("split").parquet(tmp))

    with timer.stage("check features"):
        feats = spark.read.parquet(tmp)
        by_split = {r["split"]: r["count"] for r in feats.groupBy("split").count().collect()}
        nulls = feats.where("split != 'future'").select(
            [F.avg(F.col(c).isNull().cast("double")).alias(c) for c in NUMERIC]).first().asDict()
        fut_units = feats.where("split = 'future'").where(F.col("units").isNotNull()).count()
        fut_lag = feats.where("split = 'future'").where(F.col("lag_28").isNull()).count()
        dups = feats.groupBy("item_id", "store_id", "d_num").count().where("count > 1").count()
    checks = {
        "all four splits present": set(by_split) == {"train", "valid", "test", "future"},
        "one row per item x store x day": dups == 0,
        "future rows have no units": fut_units == 0,
        "future rows have lag_28 from known sales": fut_lag < 0.01 * by_split.get("future", 1),
    }
    spark.stop()
    for c, ok in checks.items():
        print(f"[check] {'PASS' if ok else 'FAIL'}  {c}")
    if not all(checks.values()):
        print(f"[features] checks failed; previous features kept. Output left in {tmp}", file=sys.stderr)
        return 1

    if os.path.exists(args.out_dir):
        shutil.rmtree(args.out_dir)
    os.replace(tmp, args.out_dir)
    report = {
        "lake_etl_run": etl_run, "train_days": args.train_days, "horizon": HORIZON,
        "splits": {k: {"d": [lo, hi], "dates": [to_date(lo), to_date(hi)]} for k, (lo, hi) in bounds.items()},
        "rows": by_split, "categorical": CATEGORICAL, "numeric": NUMERIC,
        "null_fraction": {k: round(v, 4) for k, v in nulls.items() if v},
        "checks": checks, "stage_seconds": timer.stages,
        "total_seconds": round(time.perf_counter() - t0, 1),
    }
    with open(report_path, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"[features] rows {by_split}")
    print(f"[features] null fraction {report['null_fraction']}")
    print(f"[features] {mlflow_log(report, report_path)}")
    print(f"[features] done in {report['total_seconds']}s -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
