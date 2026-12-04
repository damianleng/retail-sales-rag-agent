"""compute: exact arithmetic on numbers taken from tool results.

A small expression evaluator over Python's AST. It allows numbers, lists, + - * / // % **,
and a few named functions. No names, attributes, imports or calls outside the whitelist,
so it can't run arbitrary code (unlike eval() or a pandas step).
"""

import ast
import json
import math
import operator
import statistics

from langchain_core.tools import tool

_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _pct_change(old, new):
    """Percent change from old to new."""
    if old == 0:
        raise ValueError("pct_change: old value is 0")
    return (new - old) / abs(old) * 100


def _share(part, total):
    """part as a percent of total."""
    if total == 0:
        raise ValueError("share: total is 0")
    return part / total * 100


def _cagr(start, end, years):
    if start <= 0 or years <= 0:
        raise ValueError("cagr: start and years must be > 0")
    return ((end / start) ** (1 / years) - 1) * 100


FUNCTIONS = {
    "round": round, "abs": abs, "min": min, "max": max, "sum": sum, "len": len,
    "sqrt": math.sqrt, "log": math.log,
    "mean": statistics.fmean, "median": statistics.median, "stdev": statistics.stdev,
    "pct_change": _pct_change, "share": _share, "cagr": _cagr,
}

MAX_POWER = 100
MAX_LIST = 10_000


def evaluate(expression: str):
    tree = ast.parse(expression, mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, (ast.List, ast.Tuple)):
            if len(node.elts) > MAX_LIST:
                raise ValueError("list too long")
            return [ev(e) for e in node.elts]
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > MAX_POWER:
                raise ValueError("exponent too large")
            return _BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in FUNCTIONS and not node.keywords:
            return FUNCTIONS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"not allowed: {ast.dump(node)[:60]}")

    return ev(tree)


@tool
def compute(expression: str) -> str:
    """Evaluate an arithmetic expression exactly. Use it instead of doing math yourself.

    Supports numbers, lists, + - * / // % ** and: round, abs, min, max, sum, len, sqrt, log,
    mean, median, stdev, pct_change(old, new), share(part, total), cagr(start, end, years).
    Examples: "pct_change(1250.5, 1310.2)", "share(4200, 15000)", "round(mean([3, 5, 8]), 2)".
    Copy the numbers exactly from earlier tool results.
    """
    try:
        return json.dumps({"result": evaluate(expression)})
    except Exception as exc:
        return json.dumps({"expression": expression, "error": str(exc)})
