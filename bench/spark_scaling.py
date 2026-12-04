"""Spark scalability: time the ETL and the feature build as data and cores grow.

    python bench/spark_scaling.py            # default grid, ~15-20 min
    python bench/spark_scaling.py --full     # cores measured on all 3 states, ~45-60 min
    python bench/spark_scaling.py --quick    # WI only, 1 vs 4 cores (tests the script), ~5 min

Run it natively with the Spark venv's python (the one with pyspark), with nothing else using
the CPU (no training run). Each run builds into bench/.work/ and is deleted afterwards, so
data/lake and data/features are never touched.

Grid
  data size  WI -> TX+WI -> CA+TX+WI, all cores
  cores      1, 2, 4, 8 (and all, if more), on WI (default) or on all 3 states (--full)

Output: bench/results/spark_scaling.json and .md (time per stage, rows/s, speedup and
efficiency vs 1 core), plus one MLflow run per configuration in experiment "scalability"
when MLFLOW_TRACKING_URI is set.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPARK = ROOT / "spark"
OUT = ROOT / "bench" / "results"
WORK = ROOT / "bench" / ".work"
STATE_SETS = [["WI"], ["TX", "WI"], ["CA", "TX", "WI"]]


def cpu_busy() -> str | None:
    """Another Spark JVM (e.g. a training run) would distort every timing."""
    ps = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    jvms = [line.strip() for line in ps.splitlines()
            if "java" in line.split(" ", 2)[-1].split(" ")[0] and "org.apache.spark" in line]
    return "\n".join(j[:200] for j in jvms) or None


def run_step(cmd: list[str], env: dict, log: Path) -> float:
    t0 = time.perf_counter()
    with log.open("a") as fh:
        proc = subprocess.run(cmd, cwd=SPARK, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[1:])} failed (exit {proc.returncode}); see {log}")
    return round(time.perf_counter() - t0, 1)


def run_config(states: list[str], cores: int, python: str, memory: str, log: Path) -> dict:
    tag = f"{'-'.join(states)}_{cores}c"
    lake, feats = WORK / f"lake_{tag}", WORK / f"features_{tag}"
    shutil.rmtree(lake, ignore_errors=True)
    shutil.rmtree(feats, ignore_errors=True)
    env = {k: v for k, v in os.environ.items() if k != "MLFLOW_TRACKING_URI"}  # no feature runs in MLflow
    env.update(SPARK_MASTER=f"local[{cores}]", SPARK_DRIVER_MEMORY=memory, PYSPARK_PYTHON=python,
               PYSPARK_DRIVER_PYTHON=python, GIT_PYTHON_REFRESH="quiet")
    try:
        etl_wall = run_step([python, "etl.py", "--raw-dir", str(ROOT / "data" / "raw"),
                             "--lake-dir", str(lake), "--states", *states, "--force"], env, log)
        feat_wall = run_step([python, "features.py", "--lake-dir", str(lake), "--out-dir", str(feats),
                              "--force"], env, log)
        etl = json.loads((lake / "_etl_report.json").read_text())
        fr = json.loads((feats / "_features_report.json").read_text())
    finally:
        for d in (lake, feats, Path(f"{feats}.tmp")):
            shutil.rmtree(d, ignore_errors=True)
    fact_rows = etl["counts"]["fact_rows"]
    return {
        "states": states, "cores": cores, "fact_rows": fact_rows,
        "feature_rows": sum(fr["rows"].values()),
        "etl_seconds": etl["total_seconds"], "features_seconds": fr["total_seconds"],
        "total_seconds": round(etl["total_seconds"] + fr["total_seconds"], 1),
        "wall_seconds": round(etl_wall + feat_wall, 1),   # includes Python and JVM start-up
        "etl_stages": etl["stage_seconds"], "features_stages": fr["stage_seconds"],
        "fact_rows_per_s": round(fact_rows / etl["total_seconds"]),
    }


def table(results: list[dict], title: str, base: dict | None) -> list[str]:
    lines = [f"### {title}", "", "| States | Cores | Fact rows | ETL s | Features s | Total s | "
             "Rows/s (ETL) | Speedup | Efficiency |", "|---" * 9 + "|"]
    for r in results:
        speed = eff = ""
        if base:
            s = base["total_seconds"] / r["total_seconds"]
            speed, eff = f"{s:.2f}x", f"{100 * s / r['cores']:.0f}%"
        lines.append(f"| {'+'.join(r['states'])} | {r['cores']} | {r['fact_rows']:,} | {r['etl_seconds']} | "
                     f"{r['features_seconds']} | {r['total_seconds']} | {r['fact_rows_per_s']:,} | {speed} | {eff} |")
    return lines + [""]


def log_mlflow(results: list[dict]) -> str:
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        return "MLflow logging skipped (MLFLOW_TRACKING_URI not set)"
    try:
        import mlflow
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("scalability")
        for r in results:
            name = f"{'+'.join(r['states'])}_{r['cores']}c"
            with mlflow.start_run(run_name=name):
                mlflow.log_params({"states": "+".join(r["states"]), "cores": r["cores"]})
                mlflow.log_metrics({k: v for k, v in r.items() if isinstance(v, (int, float))})
        return f"logged {len(results)} runs to MLflow experiment scalability"
    except Exception as exc:
        return f"MLflow logging skipped ({type(exc).__name__}: {exc})"


def main() -> int:
    ap = argparse.ArgumentParser(description="Spark ETL + features scalability benchmark")
    grid = ap.add_mutually_exclusive_group()
    grid.add_argument("--full", action="store_true", help="measure cores on all 3 states")
    grid.add_argument("--quick", action="store_true", help="WI only, 1 and 4 cores")
    ap.add_argument("--python", default=sys.executable, help="python with pyspark (default: this one)")
    ap.add_argument("--memory", default=os.getenv("SPARK_DRIVER_MEMORY", "8g"))
    ap.add_argument("--allow-busy", action="store_true", help="run even if another Spark job is running")
    args = ap.parse_args()

    busy = cpu_busy()
    if busy and not args.allow_busy:
        print(f"[bench] another Spark job is running; timings would be wrong. Stop it first "
              f"(or pass --allow-busy):\n{busy}", file=sys.stderr)
        return 2

    ncpu = os.cpu_count() or 1
    cores = sorted({c for c in (1, 2, 4, 8) if c <= ncpu} | {ncpu})
    if args.quick:
        plan = [(["WI"], 1), (["WI"], min(4, ncpu))]
    else:
        core_states = STATE_SETS[-1] if args.full else ["WI"]
        plan = [(s, ncpu) for s in STATE_SETS] + [(core_states, c) for c in cores if c != ncpu]
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    log = WORK / "spark_scaling.log"
    log.write_text("")
    print(f"[bench] {len(plan)} configurations on {ncpu} cores; Spark output in {log}")

    results = []
    for i, (states, c) in enumerate(plan, 1):
        print(f"[bench] {i}/{len(plan)} states {'+'.join(states)}, {c} cores ...", flush=True)
        r = run_config(states, c, args.python, args.memory, log)
        results.append(r)
        print(f"[bench]   ETL {r['etl_seconds']}s + features {r['features_seconds']}s "
              f"= {r['total_seconds']}s ({r['fact_rows']:,} fact rows)", flush=True)

    by_size = sorted([r for r in results if r["cores"] == ncpu], key=lambda r: r["fact_rows"])
    core_rows = sorted([r for r in results if r["states"] == results[-1]["states"]], key=lambda r: r["cores"])
    base = next((r for r in core_rows if r["cores"] == 1), None)
    md = ["## Spark scalability", "", f"Machine: {ncpu} cores, driver memory {args.memory}. "
          "Seconds are Spark job time from the ETL and feature reports (JVM start included).", ""]
    if len(by_size) > 1:
        md += table(by_size, f"Data size ({ncpu} cores)", None)
    md += table(core_rows, f"Cores ({'+'.join(results[-1]['states'])})", base)
    (OUT / "spark_scaling.json").write_text(json.dumps(
        {"cores_available": ncpu, "memory": args.memory, "grid": "full" if args.full else
         "quick" if args.quick else "default", "results": results}, indent=2))
    (OUT / "spark_scaling.md").write_text("\n".join(md))
    print("\n" + "\n".join(md))
    print(f"[bench] {log_mlflow(results)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
