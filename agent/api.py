"""FastAPI service: /ask (agent), /forecast (champion model's forecasts), /health."""

import logging

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import graph
import vector_store
from config import settings
from db_connector import get_db
from run_log import log_run
from tools.get_forecast import forecast

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Sales Analysis Agent", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[Turn] = []
    config: str = Field(default="E", pattern="^[A-Ea-e]$")


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    run = graph.answer(req.question, [t.model_dump() for t in req.history], req.config)
    run["run_id"] = log_run(run)
    return run


@app.get("/forecast")
def get_forecast(
    store_id: str | None = None, state_id: str | None = None, cat_id: str | None = None,
    dept_id: str | None = None, item_id: str | None = None,
    start_date: str | None = None, end_date: str | None = None,
    group_by: str = Query("total", pattern="^(total|date|store_id|state_id|cat_id|dept_id|item_id)$"),
    top_n: int = Query(20, ge=1, le=100),
) -> dict:
    result = forecast(store_id, state_id, cat_id, dept_id, item_id, start_date, end_date, group_by, top_n)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


@app.get("/health")
def health() -> dict:
    status = {"status": "ok", "model": settings.claude_model}
    try:
        db = get_db()
        status["lake"] = {"tables": db.tables, "data_end": db.data_end_date()}
    except Exception as exc:
        status.update(status="degraded", lake=f"unavailable: {exc}")
    try:
        with vector_store.connect() as conn:
            status["documents"] = conn.execute("SELECT COUNT(*) FROM rag_documents").fetchone()[0]
    except Exception as exc:
        status.update(status="degraded", postgres=f"unavailable: {type(exc).__name__}")
    return status
