"""Run the gold question set against the agent API and score the answers.

    python eval/run_eval.py --dry-run                   # gold answers only: no agent or Claude calls
    python eval/run_eval.py --pilot                     # 10 questions x A-E x 1   (~50 calls, ~$0.05)
    python eval/run_eval.py                             # 60 questions x A-E x 3   (~900 calls, ~$1.1-1.5)
    python eval/run_eval.py --configs C E --ids R03 X03 --repeats 1
    python eval/run_eval.py --rescore eval/results/full   # re-check saved answers: no API key, free

Needs the stack running (docker compose up): the agent at --api (default http://127.0.0.1:8080),
the lake at --lake (default data/lake) and, for forecast questions, MLflow at --mlflow
(default http://127.0.0.1:5001). The claim grader calls Claude Haiku 5.5 with ANTHROPIC_API_KEY
(read from the environment or the project's .env, only when a claim check runs).

Output in eval/results/<timestamp>/ (or --out):
  runs.jsonl    one line per question x config x repeat: the agent's response and its score
  summary.json  metrics per config and per config x category
  summary.md    the same as tables, for the report
Re-running with the same --out resumes: finished question x config x repeat lines are skipped.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import duckdb
import yaml

from score import score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONFIGS = ["A", "B", "C", "D", "E"]
# Claude Haiku 5.5, USD per token (prompts under 100K tokens); cache reads are 0.1x input.
PRICE_IN, PRICE_CACHE_READ, PRICE_OUT = 0.10e-6, 0.01e-6, 0.50e-6
GRADER_MODEL = "claude-haiku-5-5"
PILOT_PER_CATEGORY = {"lookup": 2, "ranking": 2, "extreme": 1, "trend": 1,
                      "definition": 1, "forecast": 1, "trap": 2}

LAKE_VIEWS = {
    "fact_sales": "fact_sales/**/*.parquet", "dim_item": "dim_item/*.parquet",
    "dim_store": "dim_store/*.parquet", "dim_calendar": "dim_calendar/*.parquet",
    "agg_store_dept_daily": "agg_store_dept_daily/*.parquet",
    "agg_state_cat_weekly": "agg_state_cat_weekly/*.parquet",
    "forecasts": "forecasts/**/*.parquet",
}


# ---- gold answers ------------------------------------------------------------------------

def lake_connection(lake: Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for name, rel in LAKE_VIEWS.items():
        if (lake / rel.split("/")[0]).is_dir():
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM "
                        f"read_parquet('{lake / rel}', hive_partitioning = true)")
    return con


def champion_run(mlflow_uri: str, con) -> tuple[str | None, str]:
    url = (f"{mlflow_uri}/api/2.0/mlflow/registered-models/alias"
           f"?name=demand_forecaster&alias=champion")
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return json.load(resp)["model_version"]["run_id"], "mlflow @champion"
    except Exception:
        try:
            row = con.execute("SELECT run_id FROM forecasts GROUP BY run_id "
                              "ORDER BY MAX(date) DESC, run_id DESC LIMIT 1").fetchone()
            return (row[0], "latest run in forecasts table") if row else (None, "no forecasts")
        except duckdb.Error:
            return None, "no forecasts table"


def gold_rows(con, question: dict, run_id: str | None) -> list[dict]:
    sql = question.get("sql")
    if not sql:
        return []
    if "{champion_run}" in sql:
        if run_id is None:
            raise RuntimeError("no forecast run to compare against")
        sql = sql.replace("{champion_run}", run_id)
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


# ---- calls -------------------------------------------------------------------------------

def ask(api: str, question: str, config: str, timeout: float = 240) -> dict:
    body = json.dumps({"question": question, "config": config, "history": []}).encode()
    req = urllib.request.Request(f"{api}/ask", data=body, headers={"Content-Type": "application/json"})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or attempt == 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 1:
                raise
        time.sleep(5)
    raise RuntimeError("unreachable")


class Grader:
    """Claude Haiku 5.5 at low effort; counts its own token use."""

    def __init__(self):
        self._client = None
        self.lock = threading.Lock()
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    def __call__(self, prompt: str) -> str:
        if self._client is None:
            if not os.getenv("ANTHROPIC_API_KEY"):
                from dotenv import load_dotenv
                load_dotenv(ROOT / ".env")
            import anthropic
            self._client = anthropic.Anthropic(max_retries=3)
        msg = self._client.messages.create(
            model=GRADER_MODEL, max_tokens=2000, output_config={"effort": "low"},
            messages=[{"role": "user", "content": prompt}])
        with self.lock:
            self.usage["calls"] += 1
            self.usage["input_tokens"] += msg.usage.input_tokens
            self.usage["output_tokens"] += msg.usage.output_tokens
        return "".join(b.text for b in msg.content if b.type == "text")

    def cost(self) -> float:
        return self.usage["input_tokens"] * PRICE_IN + self.usage["output_tokens"] * PRICE_OUT


def run_cost(usage: dict) -> float:
    fresh = usage.get("input_tokens", 0) - usage.get("cache_read_tokens", 0)
    return (fresh * PRICE_IN + usage.get("cache_read_tokens", 0) * PRICE_CACHE_READ
            + usage.get("output_tokens", 0) * PRICE_OUT)


# ---- summary -----------------------------------------------------------------------------

def pct(xs) -> float | None:
    xs = list(xs)
    return round(100 * sum(xs) / len(xs), 1) if xs else None


def quantile(xs, q: float) -> float | None:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def summarize(records: list[dict], grader_cost: float) -> dict:
    by_config = defaultdict(list)
    for r in records:
        by_config[r["config"]].append(r)
    summary = {"configs": {}, "by_category": {}, "grader_cost_usd": round(grader_cost, 4)}
    for cfg in sorted(by_config):
        rs = [r for r in by_config[cfg] if "score" in r]
        groups = defaultdict(list)
        for r in rs:
            groups[r["id"]].append(r["score"]["correct"])
        latencies = [r["response"]["latency_ms"] / 1000 for r in rs]
        summary["configs"][cfg] = {
            "label": rs[0]["response"]["config_label"] if rs else cfg,
            "answers": len(rs),
            "accuracy_pct": pct(r["score"]["correct"] for r in rs),
            "partial_credit_pct": pct(r["score"]["partial"] for r in rs),
            "trap_pass_pct": pct(r["score"]["correct"] for r in rs if r["category"] == "trap"),
            "answers_with_unsupported_numbers_pct": pct(bool(r["score"]["unsupported_numbers"]) for r in rs),
            "consistent_questions_pct": pct(len(set(v)) == 1 for v in groups.values() if len(v) > 1),
            "errors": sum(r["score"]["errored"] for r in rs),
            "failed_calls": sum(1 for r in by_config[cfg] if "error" in r),
            "latency_p50_s": round(statistics.median(latencies), 2) if latencies else None,
            "latency_p95_s": round(quantile(latencies, 0.95), 2) if latencies else None,
            "avg_llm_calls": round(statistics.mean(r["response"]["usage"]["llm_calls"] for r in rs), 2) if rs else None,
            "avg_tool_steps": round(statistics.mean(len(r["response"]["trace"]) for r in rs), 2) if rs else None,
            "avg_input_tokens": round(statistics.mean(r["response"]["usage"]["input_tokens"] for r in rs)) if rs else None,
            "avg_output_tokens": round(statistics.mean(r["response"]["usage"]["output_tokens"] for r in rs)) if rs else None,
            "cost_usd": round(sum(run_cost(r["response"]["usage"]) for r in rs), 4),
            "cost_per_answer_usd": round(statistics.mean(run_cost(r["response"]["usage"]) for r in rs), 5) if rs else None,
        }
        cats = defaultdict(list)
        for r in rs:
            cats[r["category"]].append(r["score"]["correct"])
        summary["by_category"][cfg] = {c: pct(v) for c, v in sorted(cats.items())}
    return summary


def summary_markdown(summary: dict) -> str:
    cfgs = summary["configs"]
    lines = ["| Config | Accuracy % | Partial % | Traps % | Unsupported numbers % | Consistent % | "
             "p50 s | p95 s | Steps | Cost / answer |", "|---" * 10 + "|"]
    for cfg, m in cfgs.items():
        lines.append(f"| {cfg} {m['label']} | {m['accuracy_pct']} | {m['partial_credit_pct']} | "
                     f"{m['trap_pass_pct']} | {m['answers_with_unsupported_numbers_pct']} | "
                     f"{m['consistent_questions_pct']} | {m['latency_p50_s']} | {m['latency_p95_s']} | "
                     f"{m['avg_tool_steps']} | ${m['cost_per_answer_usd']} |")
    cats = sorted({c for v in summary["by_category"].values() for c in v})
    lines += ["", "Accuracy % by category", "", "| Config | " + " | ".join(cats) + " |",
              "|---" * (len(cats) + 1) + "|"]
    for cfg, v in summary["by_category"].items():
        lines.append(f"| {cfg} | " + " | ".join(str(v.get(c, "")) for c in cats) + " |")
    total = sum(m["cost_usd"] for m in cfgs.values()) + summary["grader_cost_usd"]
    lines += ["", f"Total cost: ${total:.4f} (agent ${total - summary['grader_cost_usd']:.4f}, "
                  f"grader ${summary['grader_cost_usd']:.4f})"]
    return "\n".join(lines) + "\n"


def log_to_mlflow(uri: str, summary: dict, out: Path, args) -> str:
    try:
        import mlflow
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("agent-eval")
        for cfg, m in summary["configs"].items():
            with mlflow.start_run(run_name=f"eval_{cfg}", tags={"config": cfg, "label": m["label"]}):
                mlflow.log_params({"config": cfg, "repeats": args.repeats, "questions": len(args.selected),
                                   "pilot": args.pilot, "results_dir": str(out)})
                mlflow.log_metrics({k: v for k, v in m.items() if isinstance(v, (int, float)) and v is not None}
                                   | {f"acc_{c}": v for c, v in summary["by_category"][cfg].items() if v is not None})
                mlflow.log_artifact(str(out / "summary.md"))
        return "logged to MLflow experiment agent-eval"
    except Exception as exc:
        return f"MLflow logging skipped ({type(exc).__name__}: {exc})"


# ---- offline re-scoring --------------------------------------------------------------------

def rescore(folder: Path, questions: list[dict], gold: dict, run_id, args) -> int:
    from score import score as score_one
    by_id = {q["id"]: q for q in questions}
    lines = (folder / "runs.jsonl").read_text().splitlines()
    backup = folder / "runs.orig.jsonl"
    if not backup.exists():
        backup.write_text("\n".join(lines) + "\n")
    out, changed = [], 0
    for line in lines:
        r = json.loads(line)
        q = by_id.get(r["id"])
        if q is None or "score" not in r or r["id"] not in gold:
            out.append(r)
            continue
        old = r["score"]
        claims = iter([c for c in old["checks"] if c["type"] == "claim"])

        def reuse(_prompt):   # replay the stored claim verdict instead of calling Claude
            c = next(claims)
            return json.dumps({"pass": c["passed"], "reason": c["detail"]})

        r["score"] = score_one(q, gold[r["id"]], r["response"], reuse)
        if r["score"]["correct"] != old["correct"]:
            changed += 1
            print(f"[rescore] {r['id']} {r['config']} r{r['repeat']}: "
                  f"{'correct' if old['correct'] else 'wrong'} -> {'correct' if r['score']['correct'] else 'wrong'}"
                  f"  ({'; '.join(c['detail'] for c in r['score']['checks'] if not c['passed'])[:120]})")
        out.append(r)
    (folder / "runs.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in out) + "\n")
    latest = {(r["id"], r["config"], r["repeat"]): r for r in out}
    summary = summarize(list(latest.values()), 0.0)
    summary.update(forecast_run=run_id, rescored=True)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (folder / "summary.md").write_text(summary_markdown(summary))
    print(f"[rescore] {changed} verdicts changed; original lines kept in {backup.name}\n")
    print(summary_markdown(summary))
    return 0


# ---- main --------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="evaluate the agent on the gold question set")
    ap.add_argument("--questions", default=str(HERE / "questions.yaml"))
    ap.add_argument("--api", default=os.getenv("AGENT_API", "http://127.0.0.1:8080"))
    ap.add_argument("--lake", default=str(ROOT / "data" / "lake"))
    ap.add_argument("--mlflow", default=os.getenv("MLFLOW_UI", "http://127.0.0.1:5001"))
    ap.add_argument("--configs", nargs="+", default=CONFIGS, choices=CONFIGS)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--ids", nargs="+", help="only these question ids")
    ap.add_argument("--categories", nargs="+", help="only these categories")
    ap.add_argument("--pilot", action="store_true", help="10 questions across categories, 1 repeat")
    ap.add_argument("--workers", type=int, default=4, help="questions in flight at once")
    ap.add_argument("--out", help="results folder (re-use one to resume)")
    ap.add_argument("--dry-run", action="store_true", help="compute and print gold answers only")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--rescore", metavar="RESULTS_DIR",
                    help="re-score the saved answers in a results folder against freshly computed gold "
                         "answers, offline (claim-check verdicts are reused, so no Claude calls)")
    args = ap.parse_args()

    questions = yaml.safe_load(Path(args.questions).read_text())
    if args.ids:
        questions = [q for q in questions if q["id"] in args.ids]
    if args.categories:
        questions = [q for q in questions if q["category"] in args.categories]
    if args.pilot:
        taken = defaultdict(int)
        picked = []
        for q in questions:
            if taken[q["category"]] < PILOT_PER_CATEGORY.get(q["category"], 0):
                picked.append(q)
                taken[q["category"]] += 1
        questions, args.repeats = picked, 1
    args.selected = questions

    con = lake_connection(Path(args.lake))
    run_id, run_source = champion_run(args.mlflow, con)
    gold, skipped = {}, {}
    for q in questions:
        try:
            gold[q["id"]] = gold_rows(con, q, run_id)
        except Exception as exc:
            skipped[q["id"]] = f"{type(exc).__name__}: {exc}"
    print(f"[eval] {len(questions)} questions, forecasts from {run_id} ({run_source})")
    for qid, why in skipped.items():
        print(f"[eval] skipping {qid}: {why}")

    if args.rescore:
        return rescore(Path(args.rescore), questions, gold, run_id, args)

    if args.dry_run:
        for q in questions:
            if q["id"] in gold:
                rows = json.dumps(gold[q["id"]], default=str)
                print(f"{q['id']:4} {q['category']:10} {q['question']}\n     gold: {rows[:400]}")
        return 1 if skipped else 0

    out = Path(args.out) if args.out else HERE / "results" / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    runs_path = out / "runs.jsonl"
    done = set()
    if runs_path.exists():
        for line in runs_path.read_text().splitlines():
            r = json.loads(line)
            # API errors (e.g. credit ran out) are re-asked on resume, not counted as wrong answers
            if "score" in r and not r["score"]["errored"]:
                done.add((r["id"], r["config"], r["repeat"]))
    jobs = [(q, cfg, rep) for rep in range(1, args.repeats + 1) for q in questions
            for cfg in args.configs if q["id"] in gold and (q["id"], cfg, rep) not in done]
    print(f"[eval] {len(jobs)} agent calls to make ({len(done)} already done) -> {out}")

    grader, write_lock = Grader(), threading.Lock()

    def one(job):
        q, cfg, rep = job
        rec = {"id": q["id"], "category": q["category"], "config": cfg, "repeat": rep,
               "question": q["question"]}
        try:
            rec["response"] = ask(args.api, q["question"], cfg)
            rec["score"] = score(q, gold[q["id"]], rec["response"], grader)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        with write_lock, runs_path.open("a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        return rec

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            mark = ("ERROR " + rec["error"][:80]) if "error" in rec else \
                   ("ok " if rec["score"]["correct"] else "WRONG ") + \
                   "; ".join(c["detail"] for c in rec["score"]["checks"] if not c["passed"])[:120]
            print(f"[{i}/{len(jobs)}] {rec['id']} {rec['config']} r{rec['repeat']}: {mark}", flush=True)

    latest = {}   # a resumed run appends a new line for a re-asked question: keep the last one
    for line in runs_path.read_text().splitlines():
        r = json.loads(line)
        latest[(r["id"], r["config"], r["repeat"])] = r
    records = list(latest.values())
    summary = summarize(records, grader.cost())
    summary.update(questions=len(questions), repeats=args.repeats, configs=summary["configs"],
                   forecast_run=run_id, seconds=round(time.perf_counter() - t0))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out / "summary.md").write_text(summary_markdown(summary))
    print("\n" + summary_markdown(summary))
    if not args.no_mlflow:
        print(f"[eval] {log_to_mlflow(args.mlflow, summary, out, args)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
