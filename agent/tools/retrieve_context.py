"""retrieve_context: similarity search over the reference documents in pgvector."""

import json
from typing import Literal

from langchain_core.tools import tool

import vector_store
from config import settings

DocType = Literal["schema", "metric", "event", "summary", "dataset"]


@tool
def retrieve_context(query: str, doc_type: DocType | None = None) -> str:
    """Search the reference documents for business context before writing SQL.

    The documents cover: table and column meanings (doc_type "schema"), metric definitions
    such as revenue, YoY change or SNAP lift ("metric"), holidays and events with their dates
    ("event"), yearly store x category sales summaries ("summary"), and dataset caveats
    ("dataset"). Leave doc_type empty to search everything. Numbers in summaries are for
    orientation only: confirm any number you report with sql_query.
    """
    try:
        hits = vector_store.search(query, k=settings.retrieval_k, doc_type=doc_type)
    except Exception as exc:
        return json.dumps({"error": f"retrieval unavailable: {type(exc).__name__}: {exc}"})
    return json.dumps({"results": hits}, default=str, separators=(",", ":"))
