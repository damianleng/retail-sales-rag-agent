"""Spark MLlib training: compare forecasting models, tune the best with Hyperopt, register the
champion in MLflow and write its 28-day forecasts to the lake for the agent.

    python spark/train.py [--sample 1.0] [--max-evals 15] [--tune-sample 0.10] [--models lr rf gbt]
                          [--force]

Skips itself when the current demand_forecaster@champion was trained on the same data
(same ETL run, training window, splits and feature list: the "data fingerprint" tagged on
the model version) and its forecasts are in the lake. New data -> new ETL run -> new
features -> new fingerprint -> retrain. --force or FORCE_TRAIN=1 retrains anyway.

  1. Baseline: seasonal naive (each day = the same weekday in the last known week).
  2. Candidates: Linear Regression, Random Forest, Gradient-Boosted Trees (Spark MLlib
     Pipelines), fit on the train split, scored on valid and test (RMSE, MAE, WRMSSE).
  3. Hyperopt (TPE) tunes the candidate with the best valid WRMSSE; each trial trains on a
     sample of train and is scored on valid. The tuned model is scored like the others.
  4. Champion = lowest valid WRMSSE (test stays untouched for the final, reported score).
     It is refit on all labeled days (train + valid + test), predicts the 28 future days,
     and is registered in MLflow as demand_forecaster@champion. Its forecasts go to
     data/lake/forecasts/run_id=<champion run>/, which the agent's get_forecast reads.

Everything is logged to MLflow (experiment "m5-forecasting"): one parent run, a nested run
per model, per Hyperopt trial and for the champion.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time

import mlflow
import mlflow.spark
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe
from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from etl import spark_session
from features import CATEGORICAL, HORIZON, NUMERIC
from wrmsse import WRMSSE

MODEL_NAME = os.getenv("FORECAST_MODEL_NAME", "demand_forecaster")
LABEL = "units"
SEED = 42

DEFAULTS = {
    "lr": {"regParam": 0.01, "elasticNetParam": 0.0},
    "rf": {"numTrees": 30, "maxDepth": 10, "subsamplingRate": 0.7, "minInstancesPerNode": 20},
    "gbt": {"maxIter": 40, "maxDepth": 6, "stepSize": 0.1, "subsamplingRate": 0.7,
            "minInstancesPerNode": 20},
}
SPACES = {
    "lr": {"regParam": hp.loguniform("regParam", math.log(1e-4), math.log(1.0)),
           "elasticNetParam": hp.uniform("elasticNetParam", 0.0, 1.0)},
    "rf": {"numTrees": hp.quniform("numTrees", 20, 80, 10),
           "maxDepth": hp.quniform("maxDepth", 6, 14, 1),
           "subsamplingRate": hp.uniform("subsamplingRate", 0.5, 1.0),
           "minInstancesPerNode": hp.quniform("minInstancesPerNode", 1, 100, 1)},
    "gbt": {"maxIter": hp.quniform("maxIter", 20, 100, 10),
            "maxDepth": hp.quniform("maxDepth", 4, 9, 1),
            "stepSize": hp.loguniform("stepSize", math.log(0.03), math.log(0.3)),
            "subsamplingRate": hp.uniform("subsamplingRate", 0.5, 1.0),
            "minInstancesPerNode": hp.quniform("minInstancesPerNode", 1, 100, 1)},
}
INT_PARAMS = {"numTrees", "maxDepth", "maxIter", "minInstancesPerNode"}
LABELS = {"naive": "Seasonal naive", "lr": "Linear Regression", "rf": "Random Forest",
          "gbt": "Gradient-Boosted Trees"}


def data_fingerprint(freport: dict) -> str:
    """Identifies the training data: which ETL run, which window and splits, which features."""
    key = {k: freport[k] for k in ("lake_etl_run", "train_days", "splits", "categorical", "numeric")}
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]


def current_champion(fingerprint: str, lake_dir: str):
    """The registered champion if it was trained on this data and its forecasts exist, else None."""
    try:
        version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion")
    except mlflow.exceptions.MlflowException:
        return None   # no model or alias yet
    forecasts = os.path.join(lake_dir, "forecasts", f"run_id={version.run_id}")
    if version.tags.get("data_fingerprint") == fingerprint and os.path.isdir(forecasts):
        return version
    return None


def clean(params: dict) -> dict:
    return {k: int(v) if k in INT_PARAMS else float(v) for k, v in params.items()}


def pipeline(kind: str, params: dict) -> Pipeline:
    idx = [f"{c}_idx" for c in CATEGORICAL]
    stages = [StringIndexer(inputCols=CATEGORICAL, outputCols=idx, handleInvalid="keep")]
    if kind == "lr":
        ohe = [f"{c}_ohe" for c in CATEGORICAL]
        stages += [OneHotEncoder(inputCols=idx, outputCols=ohe, handleInvalid="keep"),
                   VectorAssembler(inputCols=NUMERIC + ohe, outputCol="features"),
                   LinearRegression(labelCol=LABEL, maxIter=100, **params)]
    else:
        # trees read StringIndexer's metadata, so store/dept/event are split as categories
        stages.append(VectorAssembler(inputCols=NUMERIC + idx, outputCol="features"))
        common = dict(labelCol=LABEL, maxBins=32, maxMemoryInMB=512, seed=SEED)
        model = RandomForestRegressor if kind == "rf" else GBTRegressor
        stages.append(model(**common, **params))
    return Pipeline(stages=stages)


def predict(model, df: DataFrame) -> DataFrame:
    return (model.transform(df)
            .withColumn("pred", F.greatest(F.col("prediction"), F.lit(0.0)))
            .select("item_id", "store_id", "state_id", "cat_id", "dept_id", "d_num", "date",
                    LABEL, "pred"))


def seasonal_naive(labeled: DataFrame, split: DataFrame, origin: int) -> DataFrame:
    """Each horizon day h gets the units of the same weekday in the last week before origin."""
    h = F.col("d_num") - origin
    src = labeled.select("item_id", "store_id", F.col("d_num").alias("src_d"),
                         F.col(LABEL).alias("pred"))
    return (split.withColumn("src_d", F.col("d_num") - F.ceil(h / 7) * 7)
            .join(src, ["item_id", "store_id", "src_d"], "left")
            .fillna({"pred": 0.0})
            .select("item_id", "store_id", "state_id", "cat_id", "dept_id", "d_num", "date",
                    LABEL, "pred"))


def point_metrics(preds: DataFrame) -> dict:
    r = preds.agg(F.sqrt(F.avg(F.pow(F.col(LABEL) - F.col("pred"), 2))).alias("rmse"),
                  F.avg(F.abs(F.col(LABEL) - F.col("pred"))).alias("mae")).first()
    return {"rmse": r["rmse"], "mae": r["mae"]}


def evaluate(preds: DataFrame, scorer: WRMSSE) -> dict:
    preds = preds.cache()
    out = point_metrics(preds) | scorer.score(preds)
    preds.unpersist()
    return out


def log_scores(prefix: str, scores: dict) -> None:
    mlflow.log_metrics({f"{prefix}_rmse": scores["rmse"], f"{prefix}_mae": scores["mae"],
                        f"{prefix}_wrmsse": scores["wrmsse"]}
                       | {f"{prefix}_wrmsse_{k}": v for k, v in scores["levels"].items()})


def main() -> int:
    ap = argparse.ArgumentParser(description="train, tune and register the forecasting model")
    ap.add_argument("--features-dir", default=os.getenv("FEATURES_DIR", "data/features"))
    ap.add_argument("--lake-dir", default=os.getenv("LAKE_DIR", "data/lake"))
    ap.add_argument("--models", nargs="+", default=["lr", "rf", "gbt"], choices=["lr", "rf", "gbt"])
    ap.add_argument("--sample", type=float, default=float(os.getenv("TRAIN_SAMPLE", "1.0")),
                    help="fraction of train rows used to fit the candidates")
    ap.add_argument("--tune-sample", type=float, default=float(os.getenv("TUNE_SAMPLE", "0.10")),
                    help="fraction of train rows used in each Hyperopt trial")
    ap.add_argument("--max-evals", type=int, default=int(os.getenv("MAX_EVALS", "15")))
    ap.add_argument("--no-register", action="store_true", help="skip the champion step (timing runs)")
    ap.add_argument("--force", action="store_true", default=os.getenv("FORCE_TRAIN") == "1",
                    help="retrain even if the champion was trained on the current data")
    args = ap.parse_args()

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"))
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT", "m5-forecasting"))
    with open(os.path.join(args.features_dir, "_features_report.json")) as fh:
        freport = json.load(fh)
    fingerprint = data_fingerprint(freport)
    if not args.force and not args.no_register:
        champ_version = current_champion(fingerprint, args.lake_dir)
        if champ_version is not None:
            print(f"[train] {MODEL_NAME} v{champ_version.version} (@champion) was trained on this data "
                  f"(fingerprint {fingerprint}) and its forecasts are in the lake; skipping. "
                  "Use --force to retrain.")
            return 0
    print(f"[train] data fingerprint {fingerprint}: training")
    valid_origin = freport["splits"]["valid"]["d"][0] - 1
    test_origin = freport["splits"]["test"]["d"][0] - 1

    t_start = time.perf_counter()
    spark = spark_session()
    feats = spark.read.parquet(args.features_dir).fillna(0.0, subset=NUMERIC)
    labeled = feats.where("split != 'future'")
    train = feats.where("split = 'train'")
    valid = feats.where("split = 'valid'").cache()
    test = feats.where("split = 'test'").cache()
    fit_rows = (train.sample(fraction=args.sample, seed=SEED) if args.sample < 1 else train).cache()
    tune_rows = train.sample(fraction=args.tune_sample, seed=SEED + 1).cache()
    n_fit, n_tune = fit_rows.count(), tune_rows.count()
    print(f"[train] fit rows {n_fit:,} (sample {args.sample}), tune rows {n_tune:,}, "
          f"valid {valid.count():,}, test {test.count():,}")

    t0 = time.perf_counter()
    cache_dir = os.path.join(args.features_dir, "_wrmsse")
    scorers = {"valid": WRMSSE(spark, args.lake_dir, valid_origin, cache_dir),
               "test": WRMSSE(spark, args.lake_dir, test_origin, cache_dir)}
    print(f"[train] WRMSSE scales and weights ready in {time.perf_counter() - t0:.1f}s")

    results = []

    def record(key: str, label: str, params: dict, fit_s: float, vs: dict, ts: dict) -> None:
        results.append({"model": key, "label": label, "params": params, "fit_seconds": round(fit_s, 1),
                        "valid": {k: vs[k] for k in ("rmse", "mae", "wrmsse")},
                        "test": {k: ts[k] for k in ("rmse", "mae", "wrmsse")}})
        print(f"[train] {label:32} fit {fit_s:7.1f}s | valid WRMSSE {vs['wrmsse']:.4f} "
              f"RMSE {vs['rmse']:.4f} | test WRMSSE {ts['wrmsse']:.4f}")

    with mlflow.start_run(run_name="train", tags={"stage": "train"}) as parent:
        mlflow.log_params({"fit_sample": args.sample, "tune_sample": args.tune_sample,
                           "max_evals": args.max_evals, "fit_rows": n_fit,
                           "features": ",".join(CATEGORICAL + NUMERIC), "horizon": HORIZON,
                           "lake_etl_run": freport["lake_etl_run"], "data_fingerprint": fingerprint})

        # 1. baseline
        with mlflow.start_run(run_name="seasonal_naive", nested=True, tags={"model": "naive"}):
            vs = evaluate(seasonal_naive(labeled, valid, valid_origin), scorers["valid"])
            ts = evaluate(seasonal_naive(labeled, test, test_origin), scorers["test"])
            log_scores("valid", vs)
            log_scores("test", ts)
            record("naive", LABELS["naive"], {}, 0.0, vs, ts)

        # 2. candidates with default settings
        def fit_and_score(kind: str, params: dict, rows: DataFrame, tag: str):
            with mlflow.start_run(run_name=tag, nested=True, tags={"model": kind}):
                mlflow.log_params(params | {"fit_rows": rows.count()})
                t = time.perf_counter()
                model = pipeline(kind, params).fit(rows)
                fit_s = time.perf_counter() - t
                vs = evaluate(predict(model, valid), scorers["valid"])
                ts = evaluate(predict(model, test), scorers["test"])
                mlflow.log_metric("fit_seconds", fit_s)
                log_scores("valid", vs)
                log_scores("test", ts)
            return model, fit_s, vs, ts

        for kind in args.models:
            _, fit_s, vs, ts = fit_and_score(kind, DEFAULTS[kind], fit_rows, kind)
            record(kind, LABELS[kind], DEFAULTS[kind], fit_s, vs, ts)

        # 3. Hyperopt on the best candidate family
        best_kind = min((r for r in results if r["model"] in args.models),
                        key=lambda r: r["valid"]["wrmsse"])["model"]
        tuned_params = None
        if args.max_evals > 0:
            print(f"[train] Hyperopt: {args.max_evals} trials on {LABELS[best_kind]}")
            trial_no = {"n": 0}

            def objective(space: dict) -> dict:
                params = clean(space)
                trial_no["n"] += 1
                with mlflow.start_run(run_name=f"hyperopt_{best_kind}_{trial_no['n']:02d}",
                                      nested=True, tags={"model": best_kind, "stage": "hyperopt"}):
                    mlflow.log_params(params)
                    t = time.perf_counter()
                    model = pipeline(best_kind, params).fit(tune_rows)
                    preds = predict(model, valid).cache()
                    score = scorers["valid"].score(preds)["wrmsse"]
                    preds.unpersist()
                    mlflow.log_metrics({"valid_wrmsse": score, "fit_seconds": time.perf_counter() - t})
                print(f"[hyperopt] trial {trial_no['n']:2d}: valid WRMSSE {score:.4f}  {params}")
                return {"loss": score, "status": STATUS_OK}

            best = fmin(objective, SPACES[best_kind], algo=tpe.suggest, max_evals=args.max_evals,
                        trials=Trials(), rstate=__import__("numpy").random.default_rng(SEED),
                        show_progressbar=False)
            tuned_params = clean(best)
            _, fit_s, vs, ts = fit_and_score(best_kind, tuned_params, fit_rows, f"{best_kind}_tuned")
            record(f"{best_kind}_tuned", f"{LABELS[best_kind]} (Hyperopt)", tuned_params, fit_s, vs, ts)

        champ = min((r for r in results if r["model"] != "naive"), key=lambda r: r["valid"]["wrmsse"])
        mlflow.log_params({"champion": champ["model"]})
        mlflow.log_dict({"results": results}, "model_comparison.json")
        print(f"[train] champion: {champ['label']} (valid WRMSSE {champ['valid']['wrmsse']:.4f}, "
              f"test WRMSSE {champ['test']['wrmsse']:.4f})")

        # 4. refit the champion on every labeled day, forecast the future, register it
        if not args.no_register:
            kind = champ["model"].removesuffix("_tuned")
            with mlflow.start_run(run_name="champion", nested=True,
                                  tags={"model": kind, "stage": "champion"}) as crun:
                mlflow.log_params(champ["params"] | {"refit_on": "train+valid+test"})
                mlflow.log_metrics({"valid_wrmsse": champ["valid"]["wrmsse"],
                                    "test_wrmsse": champ["test"]["wrmsse"],
                                    "test_rmse": champ["test"]["rmse"]})
                t = time.perf_counter()
                model = pipeline(kind, champ["params"]).fit(labeled)
                mlflow.log_metric("refit_seconds", time.perf_counter() - t)
                future = feats.where("split = 'future'")
                out_dir = os.path.join(args.lake_dir, "forecasts", f"run_id={crun.info.run_id}")
                (predict(model, future)
                 .select("item_id", "store_id", "date", F.lit(champ["label"]).alias("model"),
                         F.round("pred", 3).alias("predicted_units"))
                 .coalesce(1).write.mode("overwrite").parquet(out_dir))
                info = mlflow.spark.log_model(model, artifact_path="model")
            version = mlflow.register_model(info.model_uri, MODEL_NAME)
            client = mlflow.MlflowClient()
            client.set_registered_model_alias(MODEL_NAME, "champion", version.version)
            for tag, value in (("test_wrmsse", f"{champ['test']['wrmsse']:.4f}"),
                               ("data_fingerprint", fingerprint),
                               ("lake_etl_run", freport["lake_etl_run"])):
                client.set_model_version_tag(MODEL_NAME, version.version, tag, value)
            print(f"[train] registered {MODEL_NAME} v{version.version} as @champion; "
                  f"forecasts -> {out_dir}")

        mlflow.log_metric("total_seconds", time.perf_counter() - t_start)
    spark.stop()

    print("\n| Model | valid WRMSSE | test WRMSSE | test RMSE | test MAE | fit s |")
    print("|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r['label']} | {r['valid']['wrmsse']:.4f} | {r['test']['wrmsse']:.4f} | "
              f"{r['test']['rmse']:.4f} | {r['test']['mae']:.4f} | {r['fit_seconds']} |")
    print(f"[train] done in {time.perf_counter() - t_start:.0f}s (parent run {parent.info.run_id})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
