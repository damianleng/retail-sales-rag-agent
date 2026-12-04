"""Read-only DuckDB access to the Parquet lake written by the Spark ETL.

The agent never connects to a database file. At startup it registers views over the
Parquet files in an in-memory DuckDB session and then locks the session down:

  1. allowed_directories = [lake]   -> only the lake can be read
  2. enable_external_access = false -> no other files, URLs or extension installs
  3. lock_configuration = true      -> the settings above can't be changed by a query

The order matters (DuckDB docs: the allow-list can't change once external access is
off). allowed_directories also permits writes, so every statement must also pass
run_select's single-SELECT check, and the lake is mounted read-only in Docker.
"""

import datetime as dt
import decimal
import os
import threading
from dataclasses import dataclass

import duckdb

from config import settings

# view name -> Parquet files relative to the lake. Spark writes every table as a folder of
# part files; fact_sales is also partitioned into state_id=../year=.. subfolders.
LAKE_TABLES = {
    "fact_sales": "fact_sales/**/*.parquet",
    "dim_item": "dim_item/*.parquet",
    "dim_store": "dim_store/*.parquet",
    "dim_calendar": "dim_calendar/*.parquet",
    "agg_store_dept_daily": "agg_store_dept_daily/*.parquet",
    "agg_state_cat_weekly": "agg_state_cat_weekly/*.parquet",
    "forecasts": "forecasts/**/*.parquet",
}


class QueryRejected(ValueError):
    """The SQL was refused before running (not a single SELECT)."""


class QueryTimeout(TimeoutError):
    """The SQL ran longer than SQL_TIMEOUT_S and was interrupted."""


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list]
    truncated: bool

    def as_dict(self) -> dict:
        return {
            "columns": self.columns,
            "rows": self.rows,
            "row_count": len(self.rows),
            "truncated": self.truncated,
        }


def _jsonable(value):
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()
    if isinstance(value, decimal.Decimal):
        return float(value)
    return value


class LakeDB:
    def __init__(self, lake_dir: str | None = None):
        self.lake_dir = os.path.realpath(lake_dir or settings.lake_dir)
        self._conn = duckdb.connect(":memory:")
        self._conn.execute(f"SET memory_limit = '{settings.duckdb_memory_limit}'")
        self.tables = self._register_views()
        self._lock_down()

    def _register_views(self) -> list[str]:
        registered = []
        for name, rel in LAKE_TABLES.items():
            path = os.path.join(self.lake_dir, rel)
            is_dataset = "*" in rel
            exists = (os.path.isdir(os.path.join(self.lake_dir, rel.split("/")[0])) if is_dataset
                      else os.path.exists(path))
            if not exists:
                continue  # e.g. forecasts before the first training run
            source = (
                f"read_parquet('{path}', hive_partitioning = true)" if is_dataset
                else f"read_parquet('{path}')"
            )
            self._conn.execute(f"CREATE VIEW {name} AS SELECT * FROM {source}")
            registered.append(name)
        if "fact_sales" not in registered:
            raise RuntimeError(f"No lake found at {self.lake_dir} (run the Spark ETL first)")
        return registered

    def _lock_down(self) -> None:
        self._conn.execute(f"SET allowed_directories = ['{self.lake_dir}']")
        self._conn.execute("SET enable_external_access = false")
        self._conn.execute("SET lock_configuration = true")

    # ---- queries -----------------------------------------------------------------

    def run_select(self, sql: str, max_rows: int | None = None, timeout_s: float | None = None,
                   params: list | None = None) -> QueryResult:
        """Run exactly one SELECT statement with a row cap and a timeout."""
        max_rows = max_rows or settings.sql_max_rows
        timeout_s = timeout_s or settings.sql_timeout_s
        sql = sql.strip().rstrip(";").strip()
        if not sql:
            raise QueryRejected("Empty query.")

        cur = self._conn.cursor()  # one cursor per query: thread-safe, interruptible
        try:
            statements = cur.extract_statements(sql)
            if len(statements) != 1:
                raise QueryRejected("Send exactly one SQL statement.")
            if statements[0].type != duckdb.StatementType.SELECT:
                raise QueryRejected("Only SELECT queries are allowed; this database is read-only.")

            timer = threading.Timer(timeout_s, cur.interrupt)
            timer.start()
            try:
                cur.execute(sql, params or [])
                columns = [d[0] for d in cur.description]
                fetched = cur.fetchmany(max_rows + 1)
            except duckdb.InterruptException as exc:
                raise QueryTimeout(
                    f"Query exceeded {timeout_s:.0f}s. Use the agg_* tables or add filters."
                ) from exc
            finally:
                timer.cancel()
        finally:
            cur.close()

        rows = [[_jsonable(v) for v in row] for row in fetched[:max_rows]]
        return QueryResult(columns=columns, rows=rows, truncated=len(fetched) > max_rows)

    def describe(self, table: str) -> list[tuple[str, str]]:
        cur = self._conn.cursor()
        try:
            return [(r[0], r[1]) for r in cur.execute(f"DESCRIBE {table}").fetchall()]
        finally:
            cur.close()

    def data_end_date(self) -> str:
        return str(self.run_select("SELECT MAX(date) FROM fact_sales").rows[0][0])


_db: LakeDB | None = None
_db_lock = threading.Lock()


def get_db() -> LakeDB:
    global _db
    with _db_lock:
        if _db is None:
            _db = LakeDB()
        return _db
