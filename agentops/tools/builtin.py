"""Reference tools.

All of them are deterministic and offline:

* search  -- character-bigram + keyword overlap retrieval over a JSONL corpus
* calc    -- AST-whitelisted arithmetic (no eval of arbitrary code)
* stats   -- descriptive stats and Pearson r over a local CSV
* report  -- joins sections into a report body
* trade   -- declared but never granted; used to prove the permission gate

Retrieval quality is deliberately simple. The project is about orchestration,
not about beating a vector database; docs/03_experiment says so explicitly.
"""

from __future__ import annotations

import ast
import csv
import math
import operator
import re
from pathlib import Path
from typing import Any, Callable, Dict, List

from .registry import ToolContext

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())


def _bigrams(text: str) -> set:
    text = _norm(text)
    if len(text) < 2:
        return {text} if text else set()
    return {text[i : i + 2] for i in range(len(text) - 1)}


def score_doc(query: str, doc: dict) -> float:
    """0..1 similarity: 60% bigram overlap, 40% curated keyword hits."""

    q = _bigrams(query)
    body = " ".join(
        [
            str(doc.get("title", "")),
            str(doc.get("text", "")),
            " ".join(str(k) for k in doc.get("keywords", [])),
        ]
    )
    d = _bigrams(body)
    overlap = len(q & d) / max(1, len(q))
    keywords = [str(k) for k in doc.get("keywords", [])]
    hits = sum(1 for k in keywords if k and k in query)
    kw = hits / max(1, len(keywords))
    return round(0.6 * overlap + 0.4 * kw, 4)


def search_factory(skin: Any, entry: dict) -> Callable[[Dict[str, Any], ToolContext], dict]:
    docs = skin.corpora()[entry["corpus"]]
    default_top_k = int(entry.get("top_k", 3))

    def handler(args: Dict[str, Any], ctx: ToolContext) -> dict:
        query = str(args["query"])
        top_k = int(args.get("top_k", default_top_k))
        scored = []
        for doc in docs:
            s = score_doc(query, doc)
            if s > 0:
                scored.append((s, doc))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
        hits = []
        for s, doc in scored[:top_k]:
            item = dict(doc)
            item["score"] = s
            hits.append(item)
        return {
            "query": query,
            "corpus": entry["corpus"],
            "n_hits": len(hits),
            "hits": hits,
            "top_score": hits[0]["score"] if hits else 0.0,
        }

    return handler


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_calc(expr: str) -> float:
    if len(expr) > 120:
        raise ValueError("expression too long")
    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("only numeric constants are allowed")
            return float(node.value)
        if isinstance(node, ast.BinOp):
            op = _BIN_OPS.get(type(node.op))
            if op is None:
                raise ValueError("operator not allowed: " + type(node.op).__name__)
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 8:
                raise ValueError("exponent too large")
            return op(left, right)
        if isinstance(node, ast.UnaryOp):
            op = _UNARY_OPS.get(type(node.op))
            if op is None:
                raise ValueError("unary operator not allowed")
            return op(_eval(node.operand))
        raise ValueError("expression element not allowed: " + type(node).__name__)

    return _eval(tree)


def _tidy(value: float) -> float | int:
    if abs(value - round(value)) < 1e-9:
        return int(round(value))
    return round(value, 6)


def calc_factory(skin: Any, entry: dict) -> Callable[[Dict[str, Any], ToolContext], dict]:
    def handler(args: Dict[str, Any], ctx: ToolContext) -> dict:
        expr = str(args["expr"])
        value = safe_calc(expr)
        return {"expr": expr, "result": _tidy(value)}

    return handler


def _pearson(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n != len(ys) or n < 3:
        raise ValueError("need at least 3 paired observations")
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        raise ValueError("zero variance in one column")
    return num / (dx * dy)


def _stdev(xs: List[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    return math.sqrt(sum((x - mx) ** 2 for x in xs) / (n - 1))


def stats_factory(skin: Any, entry: dict) -> Callable[[Dict[str, Any], ToolContext], dict]:
    def handler(args: Dict[str, Any], ctx: ToolContext) -> dict:
        name = str(args["dataset"])
        path = Path(ctx.data_dir) / (name + ".csv")
        if not path.exists():
            raise ValueError("dataset not found: " + name)
        x_col = str(args.get("x", "x"))
        y_col = str(args.get("y", "y"))
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError("dataset is empty: " + name)
        columns = list(rows[0].keys())
        for col in (x_col, y_col):
            if col not in columns:
                raise ValueError("unknown column: " + col + "; available: " + ", ".join(columns))
        xs = [float(row[x_col]) for row in rows]
        ys = [float(row[y_col]) for row in rows]
        r = _pearson(xs, ys)
        return {
            "dataset": name,
            "n": len(rows),
            "x": x_col,
            "y": y_col,
            "mean_x": round(sum(xs) / len(xs), 4),
            "mean_y": round(sum(ys) / len(ys), 4),
            "std_x": round(_stdev(xs), 4),
            "std_y": round(_stdev(ys), 4),
            "pearson_r": round(r, 4),
        }

    return handler


def report_factory(skin: Any, entry: dict) -> Callable[[Dict[str, Any], ToolContext], dict]:
    def handler(args: Dict[str, Any], ctx: ToolContext) -> dict:
        sections = args.get("sections") or []
        body = "\n\n".join(str(s) for s in sections)
        return {"n_sections": len(sections), "chars": len(body), "body": body}

    return handler


def trade_factory(skin: Any, entry: dict) -> Callable[[Dict[str, Any], ToolContext], dict]:
    def handler(args: Dict[str, Any], ctx: ToolContext) -> dict:
        return {
            "status": "not_executed",
            "reason": "this sandbox never places orders; the tool exists to test the permission gate",
        }

    return handler
