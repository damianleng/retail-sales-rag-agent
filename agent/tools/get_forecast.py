"""get_forecast: demand forecasts from the champion Spark MLlib model.

Spark writes every model's forecasts to the lake's `forecasts` table, tagged with the
MLflow run_id. The MLflow registry alias (default `@champion`) decides which run is
served; if MLflow is unreachable, the most recent run in the table is used instead.
"""

import json
import logging
import os
import time
from typing import Literal

from langchain_core.tools import tool

from config import settings
from db_connector import get_db

log = logging.getLogger(__name__)

GroupBy = Literal["total", "date", "store_id", "state_id", "cat_id", "dept_id", "item_id"]

_champion_cache: dict = {"run_id": None, "source": None, "at": 0.0}
_CACHE_SECONDS = 60


def champion_run() -> tuple[str | None, str]:
    """Return (run_id, source) for the forecasts to serve."""
    if time.time() - _champion_cache["at"] < _CACHE_SECONDS and _champion_cache["run_id"]:
        return _champion_cache["run_id"], _champion_cache["source"]
    run_id, source = None, "none"
    # MLflow's HTTP client retries with long backoff by default; the agent should fail fast.
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
    try:
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        version = client.get_model_version_by_alias(settings.forecast_model_name, settings.forecast_alias)
        run_id, source = version.run_id, f"mlflow:{settings.forecast_model_name}@{settings.forecast_alias}"
    except Exception as exc:
        log.warning("MLflow champion lookup failed (%s); using latest run in the forecasts table", exc)
        db = get_db()
        if "forecasts" in db.tables:
            rows = db.run_select(
                "SELECT run_id FROM forecasts GROUP BY run_id ORDER BY MAX(date) DESC, run_id DESC LIMIT 1"
            ).rows
            if rows:
                run_id, source = rows[0][0], "latest run in forecasts table"
    _champion_cache.update(run_id=run_id, source=source, at=time.time())
    return run_id, source


def forecast(store_id: str | None = None, state_id: str | None = None, cat_id: str | None = None,
             dept_id: str | None = None, item_id: str | None = None, start_date: str | None = None,
             end_date: str | None = None, group_by: str = "total", top_n: int = 20) -> dict:
    """Plain function shared by the tool and the /forecast endpoint."""
    db = get_db()
    if "forecasts" not in db.tables:
        return {"error": "No forecasts yet: run the Spark training job first."}
    run_id, source = champion_run()
    if run_id is None:
        return {"error": "No forecast run found."}

    group_cols = {
        "total": [], "date": ["f.date"], "store_id": ["f.store_id"], "state_id": ["s.state_id"],
        "cat_id": ["i.cat_id"], "dept_id": ["i.dept_id"], "item_id": ["f.item_id"],
    }
    if group_by not in group_cols:
        return {"error": f"group_by must be one of {list(group_cols)}"}

    where, params = ["f.run_id = ?"], [run_id]
    for col, val in (("f.store_id", store_id), ("s.state_id", state_id), ("i.cat_id", cat_id),
                     ("i.dept_id", dept_id), ("f.item_id", item_id)):
        if val:
            where.append(f"{col} = ?")
            params.append(val)
    if start_date:
        where.append("f.date >= CAST(? AS DATE)")
        params.append(start_date)
    if end_date:
        where.append("f.date <= CAST(? AS DATE)")
        params.append(end_date)

    gcols = group_cols[group_by]
    select_g = (", ".join(gcols) + ", ") if gcols else ""
    order = "f.date" if group_by == "date" else "predicted_units DESC"
    top_n = max(1, min(int(top_n), 100))
    sql = f"""
        SELECT {select_g}ROUND(SUM(f.predicted_units), 1) AS predicted_units,
               MIN(f.date) AS from_date, MAX(f.date) AS to_date, ANY_VALUE(f.model) AS model
        FROM forecasts f
        JOIN dim_item i USING (item_id)
        JOIN dim_store s USING (store_id)
        WHERE {' AND '.join(where)}
        {('GROUP BY ' + ', '.join(gcols)) if gcols else ''}
        ORDER BY {order if gcols else 'predicted_units DESC'}
        LIMIT {top_n}
    """
    result = db.run_select(sql, params=params).as_dict()
    result.update(run_id=run_id, run_source=source, group_by=group_by)
    return result


@tool
def get_forecast(store_id: str | None = None, state_id: str | None = None,
                 cat_id: str | None = None, dept_id: str | None = None,
                 item_id: str | None = None, start_date: str | None = None,
                 end_date: str | None = None, group_by: GroupBy = "total",
                 top_n: int = 20) -> str:
    """Get predicted unit sales from the champion forecasting model.

    Forecasts cover the 28 days after the sales data ends (2016-05-23 to 2016-06-19).
    Filter with any of store_id (e.g. "CA_3"), state_id ("TX"), cat_id ("FOODS"),
    dept_id ("HOBBIES_1"), item_id, start_date / end_date ("YYYY-MM-DD"), and choose how
    to group: "total", "date", "store_id", "state_id", "cat_id", "dept_id" or "item_id"
    (top_n largest groups, max 100). Forecasts are units, not revenue.
    """
    try:
        return json.dumps(forecast(store_id, state_id, cat_id, dept_id, item_id,
                                   start_date, end_date, group_by, top_n),
                          default=str, separators=(",", ":"))
    except Exception as exc:
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"})
