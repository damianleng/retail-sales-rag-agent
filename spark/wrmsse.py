"""WRMSSE, the M5 accuracy metric, computed with Spark.

For each of the 12 M5 aggregation levels (total, state, store, category, department, ...,
item x store) every series' error over the 28-day horizon is scaled by how hard that series
is to forecast naively, then weighted by its share of revenue:

  RMSSE_i  = sqrt( mean_h (y - yhat)^2 / mean_t (y_t - y_{t-1})^2 )
             the denominator runs over the series' history before the forecast origin,
             starting at its first non-zero sale (as in M5)
  weight_i = series revenue in the 28 days before the origin / level total
  WRMSSE   = mean over the 12 levels of sum_i weight_i * RMSSE_i

Lower is better; about 0.5-0.6 was a top-50 score in the M5 competition. Scales and weights
depend only on history, so they are built once per forecast origin and cached as Parquet.
"""

import os

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

LEVELS = [
    ("total", []), ("state", ["state_id"]), ("store", ["store_id"]), ("cat", ["cat_id"]),
    ("dept", ["dept_id"]), ("state_cat", ["state_id", "cat_id"]),
    ("state_dept", ["state_id", "dept_id"]), ("store_cat", ["store_id", "cat_id"]),
    ("store_dept", ["store_id", "dept_id"]), ("item", ["item_id"]),
    ("item_state", ["item_id", "state_id"]), ("item_store", ["item_id", "store_id"]),
]
HORIZON = 28


def _key(cols: list[str]):
    return F.concat_ws("|", *cols) if cols else F.lit("total")


class WRMSSE:
    """Scales and weights for one forecast origin (the last day of known sales)."""

    def __init__(self, spark: SparkSession, lake_dir: str, origin: int, cache_dir: str):
        self.spark, self.origin = spark, origin
        path = os.path.join(cache_dir, f"origin={origin}")
        if not os.path.isdir(path):
            self._build(lake_dir).write.mode("overwrite").parquet(path)
        self.table = spark.read.parquet(path).cache()   # level, key, scale, weight

    def _build(self, lake_dir: str) -> DataFrame:
        read = lambda t: self.spark.read.parquet(os.path.join(lake_dir, t))  # noqa: E731
        hist = (read("fact_sales")
                .withColumn("d_num", F.datediff("date", F.lit("2011-01-29")) + 1)
                .where(F.col("d_num") <= self.origin)
                .join(F.broadcast(read("dim_item")), "item_id")
                .select("item_id", "store_id", "state_id", "dept_id", "cat_id", "d_num",
                        "units", "revenue")
                .cache())
        parts = []
        for level, cols in LEVELS:
            daily = (hist.groupBy(*cols, "d_num")
                     .agg(F.sum("units").alias("u"), F.sum("revenue").alias("rev"))
                     .withColumn("key", _key(cols)))
            w = Window.partitionBy("key").orderBy("d_num")
            first_sale = F.min(F.when(F.col("u") > 0, F.col("d_num"))).over(Window.partitionBy("key"))
            scale = (daily.withColumn("first", first_sale)
                     .withColumn("diff2", F.pow(F.col("u") - F.lag("u").over(w), 2))
                     .where(F.col("d_num") > F.col("first"))
                     .groupBy("key").agg(F.avg("diff2").alias("scale")))
            weight = (daily.where(F.col("d_num") > self.origin - HORIZON)
                      .groupBy("key").agg(F.sum("rev").alias("rev")))
            total = F.sum("rev").over(Window.partitionBy())
            parts.append(scale.join(weight, "key")
                         .withColumn("weight", F.col("rev") / total)
                         .where(F.col("scale") > 0)
                         .select(F.lit(level).alias("level"), "key", "scale", "weight"))
        out = parts[0]
        for p in parts[1:]:
            out = out.unionByName(p)
        return out

    def score(self, preds: DataFrame, pred_col: str = "pred") -> dict:
        """preds: one row per item x store x day in the horizon, with units and pred_col."""
        per_level = []
        for level, cols in LEVELS:
            err = (preds.groupBy(*cols, "d_num")
                   .agg(F.sum("units").alias("y"), F.sum(pred_col).alias("yhat"))
                   .withColumn("key", _key(cols))
                   .groupBy("key").agg(F.avg(F.pow(F.col("y") - F.col("yhat"), 2)).alias("mse"))
                   .join(self.table.where(F.col("level") == level), "key")
                   .agg(F.sum(F.col("weight") * F.sqrt(F.col("mse") / F.col("scale"))).alias("w")))
            per_level.append(err.withColumn("level", F.lit(level)))
        rows = per_level[0]
        for p in per_level[1:]:
            rows = rows.unionByName(p)
        levels = {r["level"]: r["w"] for r in rows.collect()}
        return {"wrmsse": sum(levels.values()) / len(levels), "levels": levels}
