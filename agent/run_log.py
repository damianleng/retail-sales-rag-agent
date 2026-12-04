"""Write each /ask run to Postgres (agent_runs) for the evaluation and the report."""

import json
import logging
import uuid

import vector_store
from config import settings

log = logging.getLogger(__name__)


def log_run(run: dict) -> str | None:
    """Insert one run; returns its run_id, or None if logging is off or Postgres is down."""
    if not settings.log_runs:
        return None
    run_id = str(uuid.uuid4())
    usage = run.get("usage", {})
    try:
        with vector_store.connect() as conn:
            conn.execute(
                """INSERT INTO agent_runs (run_id, question, resolved_question, config, model,
                       answer, answer_type, tool_calls, latency_ms,
                       input_tokens, output_tokens, cache_read_tokens, llm_calls)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s)""",
                (run_id, run["question"], run.get("resolved_question"), run["config"], run["model"],
                 json.dumps(run["result"], default=str), run["result"].get("answer_type"),
                 json.dumps(run.get("trace", []), default=str), run.get("latency_ms"),
                 usage.get("input_tokens"), usage.get("output_tokens"),
                 usage.get("cache_read_tokens"), usage.get("llm_calls")),
            )
        return run_id
    except Exception as exc:
        log.warning("could not log run to Postgres: %s", exc)
        return None
