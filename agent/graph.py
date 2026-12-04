"""The sales-analysis agent and its ablation configurations.

  A  plain LLM               - no data access (lower bound)
  B  one-shot text-to-SQL    - Claude writes one SELECT, it runs once, Claude answers
  C  ReAct + SQL             - LangGraph agent loop with sql_query + compute
  D  ReAct + SQL + retrieval - C plus retrieve_context (pgvector)
  E  full system             - D plus get_forecast (Spark MLlib champion model)

Every configuration returns the same JSON answer shape, so eval/ can score them alike.
"""

import json
import re
import threading
import time

import anthropic
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from config import settings
from db_connector import get_db
from llm import make_llm, make_simple_llm
from prompt_builder import build_schema_context, detect_output_shape, resolve_temporal_references
from tools import compute, get_forecast, retrieve_context, sql_query
from tools.sql_query import run_sql

CONFIGS = {
    "A": {"label": "Plain LLM", "mode": "plain", "tools": []},
    "B": {"label": "One-shot text-to-SQL", "mode": "oneshot", "tools": []},
    "C": {"label": "ReAct + SQL", "mode": "react", "tools": [sql_query, compute]},
    "D": {"label": "ReAct + SQL + retrieval", "mode": "react",
          "tools": [sql_query, compute, retrieve_context]},
    "E": {"label": "Full system", "mode": "react",
          "tools": [sql_query, compute, retrieve_context, get_forecast]},
}

ANSWER_FORMAT = """Reply with ONLY one JSON object, no code fences:
{"answer": "<2-4 sentence answer with the key numbers>",
 "answer_type": "single_value" | "bar_chart" | "line_chart" | "grouped_bar_chart" | "table",
 "data": [{"column": value, ...}, ...]}
- single_value: one number or fact; use "data": []
- bar_chart: items ranked by one metric; line_chart: values over dates or weeks;
  grouped_bar_chart: two or more metrics per item (e.g. 2014 vs 2015); table: anything else.
- Put the rows behind the answer in "data" (at most 20), with short column names.
- Round money to 2 decimals and percentages to 1 decimal."""

AGENT_RULES = """You are a sales analyst answering questions about Walmart sales data
(the M5 dataset: 10 stores in CA, TX and WI, 3,049 anonymized items, 2011-2016).

Rules:
- Every new number in your answer must come from a tool result. Never estimate, recall or
  invent figures; if the data can't answer the question, say so.
- Earlier replies in the conversation were computed with tool calls that are not shown to
  you. Treat them as correct: don't re-run, re-check or comment on them. Answer only the
  latest question (use earlier figures only if it refers to them).
- Write DuckDB SQL. Use the agg_* tables whenever the question is at store, department,
  category or state level; they are much faster than fact_sales.
- Revenue = units x sell_price. "Sales" without a unit means revenue (USD). Weeks are
  Walmart weeks (wm_yr_wk) unless the user says otherwise.
- Use compute for percent changes, shares, ratios and other arithmetic.
- Get extremes (highest, lowest, peak, first, last), rankings and counts ("every week",
  "how many") from SQL with MIN/MAX/ORDER BY/COUNT. Never pick them out of result rows.
- If a tool returns an error, fix the call and try again; don't give up after one error."""

TOOL_HINTS = {
    "retrieve_context": "- Use retrieve_context to look up metric definitions, event dates and "
                        "dataset caveats before you write SQL for an unfamiliar term.",
    "get_forecast": "- Use get_forecast for any question about future demand (after 2016-05-22).",
}

_cache: dict = {}
_cache_lock = threading.Lock()


# ---- helpers ---------------------------------------------------------------------

def _system(text: str) -> SystemMessage:
    # One cache breakpoint on the stable system prompt (tools render before it, also stable).
    return SystemMessage(content=[{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}])


def _text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def extract_json(text: str) -> dict:
    """Parse the model's JSON answer, tolerating code fences or a preamble."""
    candidates = [text]
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        candidates.append(fence.group(1))
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for c in candidates:
        try:
            parsed = json.loads(c)
            if isinstance(parsed, dict):
                parsed.setdefault("answer_type", "single_value")
                parsed.setdefault("data", [])
                return parsed
        except (json.JSONDecodeError, TypeError):
            continue
    if text.strip():
        return {"answer": text.strip(), "answer_type": "single_value", "data": []}
    return _error("The model returned an empty response.")


def _error(message: str) -> dict:
    return {"answer": message, "answer_type": "error", "data": []}


def _usage(messages) -> dict:
    total = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "llm_calls": 0}
    for m in messages:
        meta = getattr(m, "usage_metadata", None)
        if isinstance(m, AIMessage) and meta:
            total["llm_calls"] += 1
            total["input_tokens"] += meta.get("input_tokens", 0)
            total["output_tokens"] += meta.get("output_tokens", 0)
            total["cache_read_tokens"] += (meta.get("input_token_details") or {}).get("cache_read", 0) or 0
    return total


def _trace(messages) -> list[dict]:
    """Tool calls in order, with their (truncated) results, for the UI and the eval."""
    results = {m.tool_call_id: m.content for m in messages if isinstance(m, ToolMessage)}
    steps = []
    for m in messages:
        if isinstance(m, AIMessage):
            for call in m.tool_calls:
                out = results.get(call["id"], "")
                out = out if isinstance(out, str) else json.dumps(out, default=str)
                steps.append({"tool": call["name"], "args": call["args"],
                              "result": out[:4000] + ("..." if len(out) > 4000 else "")})
    return steps


def _refused(message) -> bool:
    return isinstance(message, AIMessage) and message.response_metadata.get("stop_reason") == "refusal"


def _history_messages(history: list[dict] | None) -> list:
    out = []
    for turn in history or []:
        role, content = turn.get("role"), str(turn.get("content", ""))
        if role == "user":
            out.append(HumanMessage(content))
        elif role == "assistant":
            out.append(AIMessage(content))
    return out


# ---- configuration builders ---------------------------------------------------------

def _schema() -> str:
    with _cache_lock:
        if "schema" not in _cache:
            _cache["schema"] = build_schema_context(get_db())
        return _cache["schema"]


def _react_agent(config: str):
    with _cache_lock:
        key = f"agent:{config}"
        if key not in _cache:
            tools = CONFIGS[config]["tools"]
            hints = "\n".join(TOOL_HINTS[t.name] for t in tools if t.name in TOOL_HINTS)
            prompt = "\n\n".join(p for p in (AGENT_RULES, hints, _cache.get("schema") or "", ANSWER_FORMAT) if p)
            _cache[key] = create_agent(make_llm(), tools, system_prompt=_system(prompt))
        return _cache[key]


def _run_plain(question: str, history: list) -> tuple[dict, list, list]:
    prompt = ("You are a sales analyst for Walmart's M5 dataset (10 stores in CA, TX and WI, "
              "2011-2016). You have NO access to the data in this mode: answer from general "
              "knowledge and say clearly when you can't know the figure.\n\n" + ANSWER_FORMAT)
    msgs = [_system(prompt), *history, HumanMessage(question)]
    reply = make_simple_llm().invoke(msgs)
    if _refused(reply):
        return _error("The request was declined by the model's safety filter."), [reply], []
    return extract_json(_text(reply)), [reply], []


def _run_oneshot(question: str, history: list) -> tuple[dict, list, list]:
    llm = make_llm()  # writing the SQL is the hard step: same effort as the agent
    write_sql = (AGENT_RULES + "\n\n" + _schema() + "\n\nWrite ONE DuckDB SELECT statement that "
                 "answers the user's question. Reply with only the SQL inside a ```sql code block.")
    sql_reply = llm.invoke([_system(write_sql), *history, HumanMessage(question)])
    if _refused(sql_reply):
        return _error("The request was declined by the model's safety filter."), [sql_reply], []
    text = _text(sql_reply)
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    sql = (m.group(1) if m else text).strip()
    result = run_sql(sql)
    trace = [{"tool": "sql_query", "args": {"sql": sql}, "result": json.dumps(result, default=str)[:4000]}]

    answer_prompt = ("You answer questions about Walmart M5 sales using ONLY the SQL result below. "
                     "If the result is an error or doesn't answer the question, say so.\n\n" + ANSWER_FORMAT)
    answer_reply = make_simple_llm().invoke([
        _system(answer_prompt),
        HumanMessage(f"Question: {question}\n\nSQL:\n{sql}\n\nResult:\n"
                     f"{json.dumps(result, default=str, separators=(',', ':'))}"),
    ])
    if _refused(answer_reply):
        return _error("The request was declined by the model's safety filter."), [sql_reply, answer_reply], trace
    return extract_json(_text(answer_reply)), [sql_reply, answer_reply], trace


def _run_react(question: str, history: list, config: str) -> tuple[dict, list, list]:
    _schema()  # make sure the schema block is built before the agent prompt
    agent = _react_agent(config)
    result = agent.invoke(
        {"messages": [*history, HumanMessage(question)]},
        config={"recursion_limit": 2 * settings.agent_max_steps + 1},
    )
    messages = result["messages"]
    final = messages[-1]
    if _refused(final):
        return _error("The request was declined by the model's safety filter."), messages, _trace(messages)
    return extract_json(_text(final)), messages, _trace(messages)


# ---- public entry point ----------------------------------------------------------------

def answer(question: str, history: list[dict] | None = None, config: str = "E") -> dict:
    """Answer one question with the given ablation configuration (A-E)."""
    config = config.upper()
    if config not in CONFIGS:
        raise ValueError(f"config must be one of {list(CONFIGS)}")

    t0 = time.perf_counter()
    resolved = resolve_temporal_references(question, get_db().data_end_date())
    hint = detect_output_shape(resolved)
    user_text = f"{resolved}\n\n{hint}" if hint else resolved
    past = _history_messages(history)

    messages, trace = [], []
    try:
        mode = CONFIGS[config]["mode"]
        if mode == "plain":
            result, messages, trace = _run_plain(user_text, past)
        elif mode == "oneshot":
            result, messages, trace = _run_oneshot(user_text, past)
        else:
            result, messages, trace = _run_react(user_text, past, config)
    except GraphRecursionError:
        result = _error(f"The agent hit its step limit ({settings.agent_max_steps}) without an answer.")
    except anthropic.AuthenticationError:
        result = _error("Claude API authentication failed: check ANTHROPIC_API_KEY.")
    except anthropic.RateLimitError:
        result = _error("Rate limited by the Claude API after retries; try again shortly.")
    except anthropic.APITimeoutError:
        result = _error("The Claude API request timed out; try again.")
    except anthropic.APIStatusError as exc:
        result = _error(f"Claude API error {exc.status_code}; try again.")
    except anthropic.APIConnectionError:
        result = _error("Could not reach the Claude API (network error).")

    return {
        "config": config,
        "config_label": CONFIGS[config]["label"],
        "model": settings.claude_model,
        "question": question,
        "resolved_question": resolved,
        "result": result,
        "trace": trace,
        "usage": _usage(messages),
        "latency_ms": round((time.perf_counter() - t0) * 1000),
    }
