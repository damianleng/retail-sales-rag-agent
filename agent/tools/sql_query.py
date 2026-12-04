"""sql_query: run one read-only SELECT against the sales lake (DuckDB)."""

import json

from langchain_core.tools import tool

from db_connector import QueryRejected, QueryTimeout, get_db


def run_sql(sql: str) -> dict:
    """Plain function (used by the tool and by the one-shot text-to-SQL baseline)."""
    try:
        return get_db().run_select(sql).as_dict()
    except (QueryRejected, QueryTimeout) as exc:
        return {"error": str(exc)}
    except Exception as exc:  # DuckDB binder/parser errors go back to the model to fix
        return {"error": f"{type(exc).__name__}: {exc}"}


@tool
def sql_query(sql: str) -> str:
    """Run ONE read-only DuckDB SELECT over the sales tables and return the rows as JSON.

    Use it for every number you report. Prefer agg_store_dept_daily / agg_state_cat_weekly
    for store, department, category and state questions; use fact_sales only for item-level
    detail, and filter it by state_id and year when possible. At most 50 rows come back
    ("truncated": true means there were more, so aggregate or add LIMIT). If the result has
    an "error", fix the SQL and try again.
    """
    return json.dumps(run_sql(sql), default=str, separators=(",", ":"))
