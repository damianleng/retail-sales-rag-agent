# A ReAct agent for Walmart sales analysis

**CSC-483/683 Cloud Computing and Machine Learning · Final project proposal · Applied track · Individual**

> **Status: proposal.** This README describes what the project will build and how it will be evaluated. Nothing is implemented yet.

---

## 1. Question

**Can an LLM agent answer analysis questions about Walmart sales accurately when it can query the sales data, look up business context, and call a demand forecast trained with Spark?**

Example questions the agent should answer:

- *"Which Texas store had the largest drop in FOODS revenue in 2015 vs 2014?"*
- *"Do SNAP days increase FOODS unit sales in Wisconsin, and by how much?"*
- *"How did HOBBIES sales in California respond to the Super Bowl each year?"*
- *"What is the forecast demand for the top 10 HOUSEHOLD items at CA_3 over the next 4 weeks?"*

The agent covers **all 10 stores across all 3 states (CA, TX, WI)**: every question can compare stores, states, categories and departments.

The project answers two measurable sub-questions:

1. **Forecasting:** which Spark MLlib algorithm (Linear Regression, Random Forest, Gradient-Boosted Trees) forecasts daily item-level demand best, and at what training cost?
2. **Agent:** how much does each component (SQL access, retrieval, forecasting tool, the ReAct loop itself) add to answer accuracy compared with a plain LLM and with one-shot text-to-SQL?

## 2. Data

**Walmart M5 Forecasting dataset** (real Walmart sales data, released for the M5 competition).

| | |
|---|---|
| Source | Zenodo mirror of the Kaggle M5 Forecasting Accuracy data: [doi:10.5281/zenodo.12636070](https://doi.org/10.5281/zenodo.12636070) |
| License | CC BY 4.0. Downloads without an account (48 MB zip, md5 `86f57416a314197f40a17cc6fc60cbb4`) |
| Coverage | 3,049 products × 10 stores (CA ×4, TX ×3, WI ×3) = **30,490 item-store series** |
| Hierarchy | 3 categories (FOODS, HOBBIES, HOUSEHOLD) → 7 departments → items; state → store |
| Time span | **1,941 days**, 2011-01-29 to 2016-05-22 |
| Files | `sales_train_evaluation.csv` (daily unit sales, wide format), `sell_prices.csv` (6.8M weekly price rows), `calendar.csv` (dates, holidays and events, SNAP days per state) |
| Size once reshaped | about **59.2M rows** (item × store × day) |

**What the data does not contain:** item IDs are anonymized (for example `HOBBIES_1_001`), so there are no product names or descriptions, and no individual transactions or customers. All analysis is at the item × store × day level. Revenue is derived as `units × sell_price` by joining the price for that store, item and week.

### Database choice: DuckDB for analytics + PostgreSQL 16 with pgvector

The choice starts from the access patterns. The project has three different workloads, and no single store serves all of them well.

| Workload | Access pattern | Store | Why |
|---|---|---|---|
| **Sales analysis** (the agent's `sql_query`) | Read-only scans and aggregations over millions of rows, a few columns at a time | **DuckDB** over Parquet | Columnar, compressed and vectorized: reads only the columns a query needs. It queries the Parquet files Spark writes directly, so there is no slow load step. |
| **Retrieval** (`retrieve_context`) | Top-k similarity search with metadata filters | **PostgreSQL + pgvector** | Mature HNSW vector index, filters by state or category in the same SQL query |
| **App state** (agent run logs, MLflow metadata) | Small transactional writes from several services at once | **PostgreSQL** | ACID and many concurrent writers |

**Why not Postgres for everything?** Postgres stores rows. To aggregate one column it reads whole rows, so a full scan of the 59.2M-row fact table is slow, and every query the agent runs adds to the answer time.

**Why not DuckDB for everything?** DuckDB allows only one writer process at a time, and its vector-search extension is still experimental. ChromaDB was considered for vectors; with a small corpus (about 1k–5k chunks) it adds a service without adding anything over pgvector.

**Aggregate tables:** Spark also precomputes summary tables, for example store × department × day (about 136k rows). Most questions are at store, department or category level and hit these instead of the 59.2M-row fact table.

**Safety:**
- The agent opens DuckDB **read-only**, with access limited to the lake directory, the configuration locked, and only single `SELECT` statements allowed.
- Every query has a timeout.
- The lake volume is mounted read-only into the agent container.

Planned layout:

```
Parquet lake (written by Spark, queried through DuckDB views)
  fact_sales(item_id, store_id, date, units, sell_price, revenue)    ~59.2M rows, partitioned by state and year
  dim_item(item_id, dept_id, cat_id)
  dim_store(store_id, state_id)
  dim_calendar(date, wm_yr_wk, weekday, month, year, event_name_1, event_type_1, event_name_2, event_type_2, snap_ca, snap_tx, snap_wi)
  agg_store_dept_daily(store_id, dept_id, date, units, revenue)       ~136k rows
  agg_state_cat_weekly(state_id, cat_id, wm_yr_wk, units, revenue)
  forecasts(item_id, store_id, date, model, predicted_units, run_id)

PostgreSQL + pgvector
  rag_documents(id, source, title, content, metadata jsonb, embedding vector(384))
  agent_runs(run_id, question, config, tool_calls jsonb, answer, latency_ms, tokens, created_at)
  mlflow (backend store for MLflow tracking and registry)
```

## 3. Architecture and plan

```
                     M5 zip (Zenodo)
                           │
                           ▼
   Spark: ETL ──► MLlib training + Hyperopt ──► MLflow tracking + registry
                           │                     (metadata in Postgres)
                           ▼
   Parquet lake: star schema · aggregate tables · forecasts
                           │
                           ▼
   DuckDB (read-only)                    Postgres + pgvector
   sql_query, get_forecast               retrieve_context, agent run logs
                           │                │
                           ▼                ▼
                  LangGraph ReAct agent (Claude)
                           │
                           ▼
              FastAPI /ask, /forecast ◄── React UI
```

### Course ingredients (individual: core + 2 add-ons)

| | Ingredient | What will be built |
|---|---|---|
| Core | **Data + storage** | A PySpark ETL job reshapes the sales file from wide to long, joins weekly prices and the calendar, handles missing prices (items not yet on sale), and computes revenue. It writes the star schema and aggregate tables as partitioned Parquet that DuckDB queries. Postgres + pgvector holds the retrieval documents and app state. Data-quality checks: row counts, nulls, negative values. |
| Core | **ML at scale** | Spark MLlib forecasts daily units per item and store. Features: lags (7, 28 days), rolling means and standard deviations, price and price change, weekday, month, events, SNAP. **Linear Regression vs Random Forest vs GBT** trained on identical splits and features. A seasonal-naive forecast (same weekday, previous week) is the baseline. |
| Core | **Evaluation** | Time-based splits (no shuffling): train up to d_1885, validation d_1886–d_1913, **test d_1914–d_1941 (the last 28 days, used once at the end)**. Rolling-origin cross-validation on the training period. Fixed seeds, mean ± std over 3 seeds. |
| Add-on | **Hyperparameter optimization** | Hyperopt with the **same evaluation budget for every model**, comparing TPE vs random search, run in parallel with SparkTrials. |
| Add-on | **MLOps** | MLflow tracks every run (parameters, metrics, training time, cluster settings). The best model is registered with a `@champion` alias. FastAPI serves `/forecast` from the registered model and `/ask` from the agent. |
| Stretch | *Monitoring* | A drift check on the price and sales distributions of incoming weeks, failing loudly when exceeded, plus agent latency and token-cost logging. Done only if time allows. |

### How Spark is used

Spark does two jobs: an **ETL** that turns the raw Walmart files into queryable tables, and **training** of the forecasting models the agent calls.

#### ETL (Extract → Transform → Load)

The raw sales file is **wide**: one row per item-store and one column per day (`d_1` … `d_1941`), which is 30,490 rows × 1,947 columns. In that form you can't ask SQL for "sales in March 2015", because the dates are column names. Prices are weekly and in a separate file, and the real dates and events are in a third.

1. **Extract:** read `sales_train_evaluation.csv`, `sell_prices.csv` and `calendar.csv` (about 450 MB).
2. **Transform:**
   - **Reshape wide → long:** one row per item, store and day, about **59.2M rows**.
   - **Join the calendar** on `d` to get the real date, the week number (`wm_yr_wk`), events and SNAP flags.
   - **Join prices** on `(store_id, item_id, wm_yr_wk)` and compute `revenue = units × sell_price`.
   - **Clean:** a missing price means the item wasn't on sale yet, so those days are dropped instead of being counted as zero sales. Check that units are never negative, row counts are as expected and keys are unique.
   - **Split into the star schema:** `fact_sales` plus the item, store and calendar dimension tables.
   - **Build aggregate tables** such as store × department × day and state × category × week.
3. **Load:** write everything as **Parquet**, partitioned by state and year, to a shared lake volume. Each Spark task writes its own files in parallel. A final step creates DuckDB views over the files, so the data isn't copied into a database.

#### Training (Spark MLlib)

- **Features** are computed with Spark window functions over each item-store's history:
  - lags of 7 and 28 days
  - rolling 7- and 28-day mean and standard deviation
  - price and price change
  - weekday, month, events, SNAP
  - category and store
- **Models:** Linear Regression, Random Forest and GBT are trained on the same features and splits and compared with the seasonal-naive baseline.
- **Tuning:** Hyperopt with SparkTrials runs hyperparameter trials as parallel Spark tasks.
- **Output:** the best model is registered in MLflow; its 28-day forecasts are written to the lake as the `forecasts` table (queryable next to actual sales in DuckDB) and served at `/forecast` for the agent's `get_forecast` tool.

#### Why Spark rather than pandas

| Reason | What it means here |
|---|---|
| **Memory** | 59.2M rows plus copies made during joins don't fit comfortably in an 8 GB container with pandas. Spark processes partitions and writes to disk when memory runs out, instead of crashing. |
| **Parallelism** | ETL, window features, tree training and Hyperopt trials run on all cores. Each item-store series is independent, so the work splits cleanly. |
| **Lazy plan** | Spark plans the whole job before running it, combining steps and avoiding intermediate copies of the reshaped table. |
| **Measurable scaling** | The same code runs on 1–8 cores and on 10%–100% of the data, which produces the scalability results in §4. It would run unchanged on a cluster. |

> **Limitation stated up front:** the project runs Spark in **local mode** (one machine, all cores). Speedups come from multiple cores and from spilling to disk, not from a multi-node cluster. The scaling experiments show how the cost grows; multi-node runs are future work.

### The agent (LangGraph + LangChain, ReAct)

The LLM is **Claude (Anthropic API)**. The model is configurable; the default is `claude-sonnet-5-5`. In a ReAct loop the agent reasons about the question, calls tools, observes the results, and repeats until it can answer with numbers that come from tool outputs.

| Tool | Purpose |
|---|---|
| `sql_query` | Turns the question into SQL over the star schema and aggregate tables and runs it on a read-only DuckDB connection. If the SQL errors, it gets the error back and retries (up to 3 times). Every query gets a `LIMIT` guard and a timeout. |
| `retrieve_context` | pgvector similarity search over the schema documentation, metric definitions (for example how revenue, SNAP days and year-over-year change are defined), event and holiday descriptions, and precomputed weekly summaries per store and category. |
| `get_forecast` | Gets demand forecasts from the registered MLflow model, or from the `forecasts` table in DuckDB for the test horizon. |
| `compute` | Derives metrics (percent change, ranking, ratios) from query results with a restricted pandas step, so the LLM doesn't do the arithmetic itself. |

**Embeddings:** Claude has no embedding endpoint, so embeddings come from a small open-source model running locally in the container (`BAAI/bge-small-en-v1.5`, 384 dimensions). That needs no second API key.

### Docker Compose services

| Service | Image / build | Role |
|---|---|---|
| `db` | `pgvector/pgvector:pg16` | Vector store (retrieval documents), agent run logs, MLflow backend store |
| `spark` | `./spark` (PySpark 4, local mode) | Downloads the data, runs ETL, trains models, runs Hyperopt, writes Parquet and forecasts to the `lake` volume |
| `mlflow` | `ghcr.io/mlflow/mlflow` | Experiment tracking and model registry (port 5001), metadata stored in Postgres |
| `agent-api` | `./agent` (FastAPI + LangGraph + embedded DuckDB) | `/ask`, `/forecast`, `/health`; mounts the `lake` volume read-only |
| `ui` | `./ui` (React + Vite, built and served by nginx) | Chat interface at `localhost:3000`: asks questions through `/ask`, shows each tool call and SQL query, and charts the results |

DuckDB is embedded in the agent's process, so it has no container of its own. The `lake` volume is shared: Spark writes to it, the agent only reads it.

Running `docker compose up` goes from downloading the raw data to a working agent with a registered model.

## 4. Evaluation

### Forecasting (Spark MLlib)

- **Metrics:** RMSE and MAE on the 28-day test horizon. M5's own weighted metric (WRMSSE) is a stretch goal. Every metric is reported as mean ± std over 3 seeds.
- **Fairness:** the same splits, features and Hyperopt budget for every model. The test set is used once, at the end.
- **Cost:** training time and Spark resources reported next to accuracy.
- **Scalability:**
  - training and ETL time vs data size: 10%, 25%, 50% and 100% of the series
  - training and ETL time vs Spark cores: 1, 2, 4, 8
  - pgvector retrieval latency vs number of documents

### Storage benchmark (DuckDB vs PostgreSQL)

This tests the database choice instead of only arguing for it.
- **Method:** run the gold set's SQL queries on DuckDB over Parquet and on the same tables loaded into PostgreSQL. Postgres gets the fact table only for this benchmark, with standard indexes.
- **Reported:** median and p95 latency per query tier, on the full fact table and on the aggregate tables, at 10%, 50% and 100% of the data.

### Agent

- **Gold question set:** about 60 questions in 3 tiers.
  - Tier 1: single lookups (20)
  - Tier 2: multi-step analysis such as comparisons, year-over-year change and event effects (25)
  - Tier 3: forecast questions (15)

  Each question's answer is computed by hand-written, hand-checked SQL.
- **Metrics:**
  - answer accuracy: numbers must be within ±1% of the gold answer, or an exact match for categorical answers
  - SQL execution success rate
  - retrieval recall@5
  - tool calls per question, latency and token cost per question
- **Ablation:** each configuration runs on the full gold set 3 times at temperature 0.

  | Config | LLM | SQL | Retrieval | Forecast tool | ReAct loop |
  |---|---|---|---|---|---|
  | A. Plain LLM | ✓ | | | | |
  | B. One-shot text-to-SQL | ✓ | ✓ | | | |
  | C. ReAct + SQL | ✓ | ✓ | | | ✓ |
  | D. ReAct + SQL + retrieval | ✓ | ✓ | ✓ | | ✓ |
  | E. Full system | ✓ | ✓ | ✓ | ✓ | ✓ |

### Success criteria

- The best Spark model beats the seasonal-naive baseline on test RMSE.
- The full agent (E) beats one-shot text-to-SQL (B) by **≥ 15 percentage points** of accuracy on Tier 2 questions.
- `docker compose up` runs end to end from a clean clone, with the README as the only instructions.

## 5. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Training on all 59.2M rows is too heavy for a laptop Docker setup (about 8 GB RAM) | The warehouse and the agent always cover **all 10 stores in all 3 states**. Only forecasting training is scaled down if needed: train on a stratified sample of series drawn from every store and category, and still forecast every series. The sampling is stated in the report. A small subset is used only for quick development runs. |
| DuckDB allows one writer, while Spark and the agent run at the same time | Spark never writes to DuckDB; it writes Parquet. The DuckDB views are created once after the ETL finishes, and the agent only opens DuckDB read-only. |
| Generated SQL is wrong but still runs | Errors are fed back for retries; read-only DuckDB, restricted file access and the timeout limit the damage; Tier 2 accuracy is measured against hand-checked SQL, so this failure is counted, not hidden |
| The LLM gives different answers between runs | Temperature 0, a fixed gold set, 3 runs per configuration, variance reported |
| API cost of the ablations | Estimate: 60 questions × 5 configurations × 3 runs ≈ 900 agent runs; cap tokens per run; use a smaller Claude model for development runs |
| The grader has no Anthropic API key | Everything except `/ask` (ETL, training, Hyperopt, MLflow, `/forecast`) runs without a key. Recorded agent transcripts and evaluation results are committed so the reported numbers can be checked. |
| Anonymized items limit product-level questions | Questions are about categories, departments, stores, states, events, prices and forecasts, which the data fully supports |

## 6. Timeline

| Week | Deliverable |
|---|---|
| 1 | This proposal. Docker Compose skeleton, data download, Spark ETL to the Parquet lake, DuckDB views, Postgres + pgvector setup |
| 2 | Forecasting features, 3 MLlib models + baseline, Hyperopt, MLflow tracking and registry |
| 3 | LangGraph agent and tools, pgvector documents, FastAPI, React UI, gold question set |
| 4 | Forecasting and agent experiments, scalability runs, storage benchmark, ablations, final report |

## 7. Tools

PySpark 4 (MLlib), Parquet, DuckDB, PostgreSQL 16 + pgvector, Hyperopt, MLflow, LangGraph, LangChain, Anthropic Claude API, sentence-transformers (bge-small), FastAPI, Docker Compose, React (Vite, TypeScript).

## 8. Planned repository layout

```
.
├── docker-compose.yml
├── .env.example            # ANTHROPIC_API_KEY=, CLAUDE_MODEL=, POSTGRES_* (no real secrets committed)
├── README.md
├── data/
│   └── download.sh         # fetches the M5 zip from Zenodo and checks its md5
├── db/
│   └── init.sql            # Postgres: pgvector extension, rag_documents, agent_runs, mlflow database
├── spark/
│   ├── Dockerfile
│   ├── etl.py              # wide → long, joins, quality checks, aggregates → Parquet lake
│   ├── build_catalog.py    # creates the DuckDB views over the Parquet lake
│   ├── features.py
│   ├── train.py            # LR / RF / GBT + seasonal-naive baseline, 3 seeds
│   ├── tune.py             # Hyperopt TPE vs random, SparkTrials
│   └── scaling.py          # data-size and core-count experiments
├── bench/
│   └── storage_bench.py    # DuckDB vs Postgres query latency
├── agent/
│   ├── Dockerfile
│   ├── graph.py            # LangGraph ReAct graph
│   ├── tools/              # sql_query (DuckDB), retrieve_context (pgvector), get_forecast, compute
│   ├── ingest_docs.py      # builds and embeds the retrieval documents
│   └── api.py              # FastAPI: /ask, /forecast, /health
├── ui/                     # React + Vite (TypeScript) chat UI
│   ├── Dockerfile          # builds the app and serves it with nginx
│   └── src/
├── eval/
│   ├── gold_questions.jsonl
│   ├── run_ablation.py
│   └── results/            # tables produced by the code (used in the report)
└── report/
```

## 9. Planned quick start

```bash
cp .env.example .env          # add your ANTHROPIC_API_KEY
docker compose up --build     # download → ETL → train → register → serve
# open http://localhost:3000 for the React UI, or call the API directly:
curl -X POST localhost:8080/ask -H 'Content-Type: application/json' \
     -d '{"question": "Which TX store had the largest FOODS revenue drop in 2015 vs 2014?"}'
```

## Data citation

Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). *M5 accuracy competition: Results, findings, and conclusions.* International Journal of Forecasting, 38(4), 1346–1364. Data: Walmart via the M5 Forecasting Accuracy competition, mirrored on Zenodo ([doi:10.5281/zenodo.12636070](https://doi.org/10.5281/zenodo.12636070)), CC BY 4.0.
