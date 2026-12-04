"""Scoring for one agent answer against its gold rows (no API calls except the claim grader).

numbers  every gold value must appear in the answer text or data, within the rounding the
         answer used ("$2.07M" covers 2,065,000-2,075,000) or 0.25% of the gold value,
         whichever is wider. Signs are ignored ("fell 3.2%" matches -3.2).
labels   every gold label (store, department, item, month, date) must appear; dates also
         match as "May 14, 2016", "May 14" or "05/14/2016". Dates are removed before
         numbers are read, so "2016-02-07" never counts as the figure 2 or 7. ordered=True checks the order.
claim    a Haiku grader judges the answer against the gold rows and a written expectation.

unsupported_numbers  numbers in the answer text that appear in no tool result or tool input
         (years, small counts up to 31 and numbers taken from the question are ignored).
         For config A, which has no tools, every figure is unsupported.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass

GOLD_REL_TOL = 0.0025

_MULT = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6,
         "b": 1e9, "bn": 1e9, "billion": 1e9}
_NUM = re.compile(
    r"(?<![\w.])-?\$?\s?(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?P<dec>\.\d+)?"
    r"(?:\s?(?P<suf>thousand|million|billion|bn|mn|[kKmMbB])(?![a-zA-Z]))?\s?(?P<pct>%)?")


_JSON_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w.])")


@dataclass
class Num:
    value: float
    tol: float          # half a unit of the last digit shown, in absolute terms
    pct: bool = False


_MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_DATES = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[t ]\d{2}:\d{2}(?::\d{2})?)?\b"         # 2016-02-07, with time
    r"|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b"                               # 2/7/2016, 02/07
    r"|\b" + _MONTHS + r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b"    # Feb 7, February 7th, 2016
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+" + _MONTHS + r"(?:\s+\d{4})?\b"     # 7 February 2016
    r"|\b" + _MONTHS + r"\s+\d{4}\b",                                    # February 2016
    re.IGNORECASE)


def extract_numbers(text: str) -> list[Num]:
    """Numbers in prose, with dates removed first (a date is a label, not a figure)."""
    out = []
    for m in _NUM.finditer(_DATES.sub(" ", text or "")):
        digits = m.group("int").replace(",", "")
        dec = m.group("dec") or ""
        suf = (m.group("suf") or "").lower()
        mult = _MULT.get(suf, 1.0)
        value = float(digits + dec) * mult
        places = len(dec) - 1 if dec else 0
        out.append(Num(value, 0.5 * 10 ** -places * mult, bool(m.group("pct"))))
    return out


def data_numbers(rows: list) -> list[Num]:
    out = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        for v in row.values():
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                out.append(Num(float(v), 0.0))
            elif isinstance(v, str):
                out.extend(extract_numbers(v))
    return out


MAX_ROUNDING = 0.05   # a shown number may round away at most 5% of the gold value


def matches(gold: float, n: Num) -> bool:
    """n equals gold within its own rounding ("$2.07M", "30%") or 0.25% of gold. Rounding only
    counts when it is fine enough: "2" does not match 2.08 (+-0.5 is 24% of it), "2.1" does."""
    g, v = abs(gold), abs(n.value)
    tol = n.tol if n.tol <= MAX_ROUNDING * g else 0.0
    return abs(v - g) <= max(tol + 1e-9, GOLD_REL_TOL * g, 1e-9)


# ---- labels ------------------------------------------------------------------------------

def label_variants(value) -> list[str]:
    if isinstance(value, (dt.date, dt.datetime)):
        d = value if isinstance(value, dt.date) else value.date()
        return [d.isoformat(), d.strftime("%B %-d, %Y"), d.strftime("%b %-d, %Y"),
                d.strftime("%B %-d"), d.strftime("%b %-d"), d.strftime("%m/%d/%Y"),
                d.strftime("%-m/%-d/%Y"), d.strftime("%-d %B %Y")]
    s = str(value)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return label_variants(dt.date.fromisoformat(s))
    return [s]


def find_label(value, haystack: str) -> int:
    """Index of the first variant of value in haystack (case-insensitive), or -1."""
    low = haystack.lower()
    hits = []
    for v in label_variants(value):
        pattern = r"(?<![a-z0-9_])" + re.escape(v.lower()) + r"(?![a-z0-9_])"
        m = re.search(pattern, low)
        if m:
            hits.append(m.start())
    return min(hits) if hits else -1


# ---- checks ------------------------------------------------------------------------------

def answer_text(result: dict) -> str:
    return str(result.get("answer", ""))


def check_numbers(check: dict, gold_rows: list[dict], result: dict) -> tuple[bool, str]:
    found = extract_numbers(answer_text(result)) + data_numbers(result.get("data"))
    missing = []
    for row in gold_rows:
        for col in check["cols"]:
            g = row.get(col)
            if g is None:
                continue
            if not any(matches(float(g), n) for n in found):
                missing.append(f"{col}={g:,.4g}" if isinstance(g, float) else f"{col}={g}")
    return not missing, ("all numbers found" if not missing else "missing " + ", ".join(missing))


def check_labels(check: dict, gold_rows: list[dict], result: dict) -> tuple[bool, str]:
    labels = [row[check["col"]] for row in gold_rows if row.get(check["col"]) is not None]
    text = answer_text(result)
    data_text = " | ".join(json.dumps(r, default=str) for r in (result.get("data") or []))
    pos_text = [find_label(v, text) for v in labels]
    pos_data = [find_label(v, data_text) for v in labels]
    missing = [str(v) for v, a, b in zip(labels, pos_text, pos_data) if a < 0 and b < 0]
    if missing:
        return False, "missing " + ", ".join(missing)
    if check.get("ordered") and len(labels) > 1:
        for positions in (pos_text, pos_data):
            if all(p >= 0 for p in positions) and positions == sorted(positions):
                return True, "all labels found, in order"
        return False, "labels found but not in the gold order"
    return True, "all labels found"


def json_numbers(value) -> list[Num]:
    """Numbers inside a JSON value. Compact JSON like [0,1301,6196.1] must not be read as
    comma-grouped prose numbers, so parse it first and fall back to text only for strings."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            if value.lstrip()[:1] in "{[":   # JSON cut off at 4,000 chars: plain JSON numbers
                return [Num(float(m), 0.0) for m in _JSON_NUM.findall(value)]
            return extract_numbers(value)
        if isinstance(value, str):
            return extract_numbers(value)
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        return [Num(float(value), 0.0)]
    items = value.values() if isinstance(value, dict) else value if isinstance(value, list) else []
    return [n for v in items for n in json_numbers(v)]


def unsupported_numbers(question: str, result: dict, trace: list[dict]) -> list[float]:
    """Figures in the answer text that no tool returned or received."""
    sources = []
    for step in trace or []:
        sources.extend(json_numbers(step.get("result", "")))   # truncated results fall back to text
        sources.extend(json_numbers(step.get("args", {})))
    asked = extract_numbers(question)
    out = []
    for n in extract_numbers(answer_text(result)):
        v = abs(n.value)
        if (n.tol == 0.5 and not n.pct and (v <= 31 or 2011 <= v <= 2016)):
            continue   # small counts, days of the month, years
        if any(matches(v, q) or matches(q.value, n) for q in asked):
            continue
        if any(matches(s.value, n) or matches(v, s) for s in sources):
            continue
        out.append(n.value)
    return out


GRADER_PROMPT = """You grade one answer from a sales-data assistant. Decide if the answer meets the
expectation, using the gold rows (computed from the database) as the truth.

Question: {question}

Expectation: {expect}

Gold rows (JSON): {gold}

Assistant's answer: {answer}
Assistant's data rows (JSON): {data}

Reply with ONLY a JSON object: {{"pass": true or false, "reason": "<one sentence>"}}"""


def check_claim(check: dict, gold_rows: list[dict], result: dict, question: str, grader) -> tuple[bool, str]:
    prompt = GRADER_PROMPT.format(
        question=question, expect=check["expect"],
        gold=json.dumps(gold_rows, default=str) if gold_rows else "(none: judge from the expectation)",
        answer=answer_text(result), data=json.dumps(result.get("data") or [], default=str)[:3000])
    reply = grader(prompt)
    m = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        verdict = json.loads(m.group(0)) if m else {}
        return bool(verdict.get("pass")), str(verdict.get("reason", ""))[:300]
    except json.JSONDecodeError:
        flag = re.search(r'"pass"\s*:\s*(true|false)', reply)
        if flag:
            return flag.group(1) == "true", "(reply repaired) " + reply[:280]
        return False, f"grader reply not JSON: {reply[:200]}"


def score(question: dict, gold_rows: list[dict], response: dict, grader) -> dict:
    """Score one /ask response. grader(prompt) -> text is only called for claim checks."""
    result = response.get("result") or {}
    errored = result.get("answer_type") == "error"
    results = []
    for check in question["checks"]:
        if errored:
            ok, why = False, "agent returned an error"
        elif check["type"] == "numbers":
            ok, why = check_numbers(check, gold_rows, result)
        elif check["type"] == "labels":
            ok, why = check_labels(check, gold_rows, result)
        elif check["type"] == "claim":
            ok, why = check_claim(check, gold_rows, result, question["question"], grader)
        else:
            raise ValueError(f"unknown check type {check['type']}")
        results.append({"type": check["type"], "passed": ok, "detail": why})
    passed = sum(r["passed"] for r in results)
    return {
        "correct": passed == len(results),
        "partial": passed / len(results),
        "checks": results,
        "errored": errored,
        "unsupported_numbers": unsupported_numbers(question["question"], result, response.get("trace")),
    }
