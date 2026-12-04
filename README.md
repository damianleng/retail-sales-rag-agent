# Retail Sales RAG Agent

**CSC-483/683 Cloud Computing and Machine Learning · Final project · Applied track · Individual**

An LLM agent that answers analysis questions about Walmart's M5 sales data: 10 stores in
California, Texas and Wisconsin, 3,049 items, 2011-01-29 to 2016-05-22. It writes and runs SQL,
looks up metric definitions and event dates, reads demand forecasts from a Spark MLlib model,
and returns an answer with a chart, a table and every step it took.

```
M5 data (Zenodo) ──► Spark ETL ──► Parquet lake ──► DuckDB ──┐
                         │                                    ├──► LangGraph ReAct agent (Claude Haiku 5.5)
                         └──► Spark MLlib + Hyperopt ──► forecasts         │
                                    │ MLflow                               ├── FastAPI  :8080
              Postgres + pgvector (documents, MLflow, run log) ────────────┘
                                                                           React UI :3000
```

| Component | Technology |
|---|---|
| ETL and features | PySpark 4.3 (local mode), Parquet |
| Forecasting | Spark MLlib: Linear Regression, Random Forest, Gradient-Boosted Trees; Hyperopt tuning |
| Experiment tracking | MLflow 3 (runs, registry with a `@champion` alias) |
| Analytics queries | DuckDB over the Parquet lake (read-only) |
| Retrieval | PostgreSQL 16 + pgvector, local `BAAI/bge-small-en-v1.5` embeddings |
| Agent | LangGraph + LangChain, Claude Haiku 5.5 (`claude-haiku-5-5`) |
| App | FastAPI, React + Vite + Recharts, nginx, Docker Compose |

---

## Quick start (about 10 minutes, no training needed)

**You need:**
- **Docker Desktop**, with at least 8 GB of memory set under Settings → Resources (the Spark
  jobs use up to 6 GB), and about 5 GB of free disk.
- **An Anthropic API key**, used only to answer questions. Asking costs about $0.0005 per
  question. Everything else runs without a key.

**1. Get the code and add your key**
```bash
git clone https://github.com/damianleng/retail-sales-rag-agent.git
cd retail-sales-rag-agent
cp .env.example .env
```
Open `.env` and set `ANTHROPIC_API_KEY=...`. Leave every other setting at its default.

**2. Start everything**
```bash
docker compose up -d --build
```
The first start builds the images (a few minutes), then runs the pipeline on its own:

1. `spark-etl` downloads the M5 data (48 MB, md5-checked), builds the Parquet lake
   (46.9M sales rows, about 2 minutes) and copies in the shipped forecasts (see below).
2. `spark-features` builds the feature table (about 1 minute).
3. `agent-api` embeds the reference documents into pgvector and starts.
4. `client` serves the UI.

Check progress with `docker compose ps`. The two Spark jobs end as `Exited (0)`, and the other
four services become `healthy`:
```bash
docker compose ps
docker compose logs -f spark-etl      # optional: watch the ETL
```

**3. Open the app**

| URL | What |
|---|---|
| http://localhost:3000 | The chat UI |
| http://localhost:8080/health | Agent status: tables, document count, model |
| http://localhost:5001 | MLflow UI |

### Questions to try

The answers below were checked against the data, so they show what correct looks like.

| Question | Correct answer |
|---|---|
| What was the event effect of the 2016 Super Bowl on total units across all stores? | −2.1% (46,893 units vs a 47,891.25 average of the 4 previous Sundays) |
| What is the SNAP lift for FOODS units in Wisconsin over the whole dataset? | +30.0% |
| Which 5 departments had the highest revenue in California in 2015? | FOODS_3 ($6,479,949.52), HOUSEHOLD_1, HOBBIES_1, FOODS_2, HOUSEHOLD_2 |
| Which Texas store had the largest drop in FOODS revenue in 2015 vs 2014? | None dropped: all three grew (TX_3 +$179,495.30) |
| What is the forecast demand for HOUSEHOLD at store CA_3 over the next 4 weeks? | About 50,977 units (2016-05-23 to 2016-06-19) |

- **Configurations:** the buttons under the input switch between them. **E** (full system) is the
  default; **A** is the model with no data access, for comparison.
- **Steps:** open "N steps" under an answer to see the SQL, the documents and the forecast lookups it used.

You can also call the API directly:
```bash
curl -s -X POST localhost:8080/ask -H 'Content-Type: application/json' \
     -d '{"question": "What is the SNAP lift for FOODS units in Wisconsin?", "config": "E"}'
curl -s "localhost:8080/forecast?store_id=CA_3&cat_id=HOUSEHOLD"      # no API key needed
```

### Stopping and restarting

```bash
docker compose down          # stop; data, documents and MLflow history are kept
docker compose up -d         # start again (the Spark jobs see current outputs and skip in seconds)
```
Don't use `docker compose down -v` unless you want a full reset: it deletes the Postgres and
MLflow volumes, including any models you trained. The data lake in `./data` stays either way.

---

## The forecasts ship with the repository

Training takes about 2 hours, so the champion model's output is included:

- `artifacts/forecasts/…/part-00000.zstd.parquet`: 853,720 rows, 30,490 item-store series × 28
  days (2016-05-23 to 2016-06-19), 1.6 MB.
- `artifacts/champion.json`: the model, its settings and scores, the training results of every
  model, the data fingerprint and the file's SHA-256 checksum.

`spark-etl` runs `spark/seed_forecasts.py` after the ETL. It copies the shipped forecasts into
`data/lake/forecasts/` only if no forecasts are there yet, and checks the checksum first. It
never overwrites forecasts from your own training run. The data is the same md5-checked
download, so the lake you build matches the one the forecasts were made from.

A fresh MLflow has no registered model, so the forecast tool uses the latest run in the
forecasts table, which is the shipped run. Your MLflow UI starts empty: the training history
lives in `artifacts/champion.json` and in `report/findings.md`.

---

## Results

Full details, method and caveats are in [`report/findings.md`](report/findings.md). Raw outputs
are in `eval/results/` and `bench/results/`.

**Forecasting** (28-day test window; WRMSSE is the M5 competition metric, lower is better):

| Model | Valid WRMSSE | Test WRMSSE | Fit time |
|---|---|---|---|
| Seasonal naive (baseline) | 0.9228 | 0.8697 | 0 s |
| Linear Regression | 0.6988 | 0.7189 | 71 s |
| Random Forest | 0.7107 | 0.7478 | 7.6 min |
| Gradient-Boosted Trees | 0.5738 | 0.6262 | 17 min |
| **GBT + Hyperopt (champion, chosen on validation)** | **0.5660** | 0.6315 | 29 min |

**Agent** (60 gold questions with SQL-computed answers, configs A–E, Claude Haiku 5.5):

| Config | Accuracy | Median latency | Cost / question |
|---|---|---|---|
| A. Plain LLM (no data) | 13.3% | 1.1 s | $0.00013 |
| B. One-shot text-to-SQL | 91.7% | 3.3 s | $0.00047 |
| C. ReAct + SQL | 98.3% | 2.6 s | $0.00048 |
| D. + retrieval (pgvector) | 100% | 2.7 s | $0.00054 |
| E. + forecast tool (full system) | 100% | 2.4 s | $0.00048 |

**Benchmarks:**
- **Storage:** DuckDB on Parquet is 36–145× faster than PostgreSQL on analytical queries and
  takes 0.11 GB vs 5.38 GB. Postgres is faster only on indexed single-row lookups.
- **Retrieval:** recall@4 is 96.7% over 30 queries.
- **Spark:** the full ETL + features pipeline processes 46.9M rows in 2.6 minutes on a 10-core
  laptop. Core scaling is limited at this data size (1.5× on 10 cores).

---

## Reproducing the results (optional)

These steps need Python 3.12, [uv](https://docs.astral.sh/uv/) and, for Spark, Java 17 or newer.
Create two environments from the project root: one for the agent, evaluation and benchmarks, and
one for Spark.

```bash
uv venv .venv --python 3.12
uv pip install -p .venv -r agent/requirements.txt

uv venv spark/.venv --python 3.12
uv pip install -p spark/.venv -r spark/requirements.txt
```

Keep the stack running (`docker compose up -d`) for everything below.

### Agent evaluation (`eval/`)

`eval/questions.yaml` holds 60 questions in 7 categories:

| Category | Questions |
|---|---|
| Lookup | 12 |
| Ranking | 10 |
| Extreme and count | 8 |
| Trend | 8 |
| Definition | 8 |
| Forecast | 6 |
| False premise or out-of-scope trap | 8 |

Each question has a gold SQL query, which is run on the lake at scoring time.

```bash
source .venv/bin/activate

python eval/run_eval.py --rescore eval/results/full   # re-check our 420 saved answers: free, no API key, seconds
python eval/run_eval.py --dry-run                     # print the gold answers only: free
python eval/run_eval.py --pilot                       # 10 questions × A–E: ~$0.03, ~3 min
python eval/run_eval.py --repeats 1                   # 60 questions × A–E: ~$0.15, ~10 min
```
- **Scoring:** answers are scored on numbers (within the answer's own rounding), labels (stores,
  departments, dates, ranking order) and, for yes/no claims and traps, a short Claude Haiku grader.
- **Output:** each run writes `runs.jsonl` (every answer with its SQL and score), `summary.json`
  and `summary.md` to `eval/results/<timestamp>/`, and logs to MLflow experiment `agent-eval`.
- **API key:** the grader reads `ANTHROPIC_API_KEY` from `.env`.

### Benchmarks (`bench/`)

All three are free (no Claude calls). Run them one at a time, with nothing else using the CPU.

```bash
python bench/retrieval.py                       # pgvector recall@4 / MRR, ~1 min
python bench/storage.py                         # DuckDB vs Postgres, ~5 min, needs ~8 GB free disk
spark/.venv/bin/python bench/spark_scaling.py   # Spark data-size and core scaling, ~10 min
```
- **Output:** each script writes a `.json` and a `.md` to `bench/results/`.
- **`storage.py`** copies the 46.9M rows into a temporary Postgres table and drops it afterwards.
- **`spark_scaling.py`** builds into `bench/.work/` and never touches `data/`.

### Training the forecasting models

Training runs natively with the Spark environment. It reads the features that `docker compose up`
built and logs to the MLflow server at http://localhost:5001.

```bash
export PYSPARK_PYTHON=$PWD/spark/.venv/bin/python
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001
spark/.venv/bin/python spark/train.py --sample 0.05 --max-evals 3 --no-register   # quick check (see below)
spark/.venv/bin/python spark/train.py                                             # full run as reported, ~2 h on 10 cores
```

What a run does:
1. Trains the seasonal-naive baseline, Linear Regression, Random Forest and GBT.
2. Tunes the best family with Hyperopt (TPE, 15 trials on a 10% sample).
3. Picks the champion on validation WRMSSE.
4. Retrains the champion on all labeled days.
5. Writes its 28-day forecasts to `data/lake/forecasts/run_id=<run>/`.
6. Registers it in MLflow as `demand_forecaster@champion`.

- **The quick check** trains and scores every model and the Hyperopt trials on 5% of the training
  rows, logs them to MLflow, and leaves the champion and the forecasts unchanged. It takes roughly
  10–20 minutes; the first run adds about 3 minutes to build the WRMSSE weights, which are then cached.
- **Without `--no-register`,** the champion is always refit on all 12.8M labeled rows (about
  30 minutes for the tuned GBT), even when `--sample` is used.
- **Re-runs:** a second run on unchanged data is skipped; `--force` retrains anyway. After training, restart the
agent so it picks up the new run: `docker compose restart agent-api`.

---

## Configuration

Everything lives in `.env`, and the defaults work as they are.

| Setting | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Required to ask questions |
| `CLAUDE_EFFORT` / `CLAUDE_EFFORT_SIMPLE` | `medium` / `low` | Reasoning effort for the agent / for single calls |
| `AGENT_MAX_STEPS` | `12` | Maximum tool-calling rounds per question |
| `SQL_TIMEOUT_S`, `SQL_MAX_ROWS` | `20`, `50` | Per-query limits for the agent |
| `RETRIEVAL_K` | `4` | Documents returned per search |
| `SPARK_DRIVER_MEMORY` | `4g` | Spark memory inside Docker (container limit 6g) |
| `TRAIN_DAYS` | `365` | Days of history in the training split |

Ports (all bound to localhost only):

| Port | Service |
|---|---|
| 3000 | UI |
| 8080 | Agent API |
| 5001 | MLflow (5000 is taken by macOS AirPlay) |
| 5434 | Postgres |

To change one, set `CLIENT_HOST_PORT`, `MLFLOW_HOST_PORT` or `POSTGRES_HOST_PORT` in `.env`.

## Troubleshooting

| Problem | Fix |
|---|---|
| A Spark job exits with code 137, or "Killed" | Docker needs more memory: Settings → Resources → 8 GB or more |
| "port is already allocated" | Change the port in `.env` (see Configuration), then `docker compose up -d` |
| The UI says the agent is unreachable | It is still starting (it embeds the documents first). Wait for `docker compose ps` to show `agent-api` healthy |
| "Claude API authentication failed" in an answer | Check `ANTHROPIC_API_KEY` in `.env`, then `docker compose up -d --force-recreate agent-api` |
| Rebuild the lake or the features on purpose | `FORCE_ETL=1 docker compose run --rm spark-etl` or `FORCE_FEATURES=1 docker compose run --rm spark-features` |

## Repository layout

```
.
├── docker-compose.yml        # db, mlflow, spark-etl, spark-features, agent-api, client
├── .env.example              # copy to .env and add ANTHROPIC_API_KEY
├── artifacts/                # shipped champion forecasts + champion.json
├── spark/                    # Spark jobs
│   ├── download.py           #   M5 zip from Zenodo, md5 check
│   ├── etl.py                #   wide → long, joins, 17 data-quality checks → Parquet lake
│   ├── features.py           #   22 lag/rolling/price/calendar features, time-based splits
│   ├── train.py              #   LR / RF / GBT + baseline, Hyperopt, MLflow registry, forecasts
│   ├── wrmsse.py             #   the M5 WRMSSE metric (12 aggregation levels)
│   └── seed_forecasts.py     #   copies the shipped forecasts into the lake
├── agent/                    # FastAPI + LangGraph agent
│   ├── graph.py              #   configs A–E and the agent rules
│   ├── tools/                #   sql_query, compute, retrieve_context, get_forecast
│   ├── docs/                 #   metric, dataset and schema documents for retrieval
│   ├── ingest_docs.py        #   embeds the documents (plus event and summary documents) into pgvector
│   └── api.py                #   /ask, /forecast, /health
├── client/                   # React + Vite UI, served by nginx (proxies /api to the agent)
├── db/init.sql               # pgvector extension, documents, run log, MLflow database
├── mlflow/                   # MLflow server image
├── eval/                     # gold questions, runner, scorer, saved results
├── bench/                    # retrieval, storage and Spark scaling benchmarks, saved results
└── report/findings.md        # all measured results, with method and caveats
```

## Data and citation

M5 Forecasting Accuracy data (Walmart), mirrored on Zenodo,
[doi:10.5281/zenodo.12636070](https://doi.org/10.5281/zenodo.12636070), CC BY 4.0. Items, stores
and departments are anonymized: the data has no product names, costs or customers.

Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). *M5 accuracy competition: Results,
findings, and conclusions.* International Journal of Forecasting, 38(4), 1346–1364.
