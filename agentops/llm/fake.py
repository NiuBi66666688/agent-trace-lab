"""Deterministic rule-based provider ("FakeLLM").

Why this exists
---------------
The project must run with no network and no API key, and the evaluation must be
reproducible. So the "model" here is a small deterministic policy:

* planner  -- search first, then compute if the query asks for a calculation
* critic   -- score aspect coverage against the skin's aspect table
* writer   -- quote evidence sentences, then fill a skin answer template

It is NOT a language model and the metrics must not be read as model quality.
What it *does* prove is that routing, validation, guardrails, refusal and tracing
behave correctly and reproducibly. Swapping in a real provider changes only this
file (see openai_compat.py); the trace schema and the metrics stay identical.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from .base import Decision, DecisionContext

CJK_SPLIT = re.compile(r"[。；\n]")


class _SafeMap(dict):
    def __missing__(self, key: str) -> str:  # noqa: D401 - format_map hook
        return "{" + key + "}"


def _fmt_number(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if abs(value - round(value)) < 1e-9:
            return str(int(round(value)))
        return ("%.4f" % value).rstrip("0").rstrip(".")
    return str(value)


def _fmt_exact(value: Any) -> str:
    if isinstance(value, float) and not abs(value - round(value)) < 1e-9:
        return ("%.4f" % value).rstrip("0").rstrip(".")
    return _fmt_number(value)


def _fmt_gist(value: Any) -> str:
    """Deliberately sloppy summary form: rounds 0.9 to 1.

    This is the behaviour the output guard is supposed to catch: a gist is not a
    citation, and a number that only exists in the gist must not ship.
    """

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(int(round(float(value))))
    return str(value)


def _bigrams(text: str) -> set:
    text = re.sub(r"\s+", "", text.lower())
    if len(text) < 2:
        return {text} if text else set()
    return {text[i : i + 2] for i in range(len(text) - 1)}


def _best_sentence(query: str, text: str) -> str:
    parts = [p.strip() for p in CJK_SPLIT.split(text) if p.strip()]
    if not parts:
        return text.strip()
    q = _bigrams(query)
    best = parts[0]
    best_score = -1.0
    for part in parts:
        overlap = len(q & _bigrams(part))
        if overlap > best_score:
            best_score = overlap
            best = part
    return best


class FakeProvider:
    """Rule policy with a fixed seed (the seed is recorded but behaviour is stable)."""

    name = "fake-rule-v1"

    def __init__(self, seed: int = 7) -> None:
        self.seed = seed

    # -- entry point -----------------------------------------------------
    def decide(self, ctx: DecisionContext) -> Decision:
        if ctx.role == "planner":
            return self._plan(ctx)
        if ctx.role == "critic":
            return self._critic(ctx)
        if ctx.role == "writer":
            return self._write(ctx)
        return Decision(action="refuse", reason="unknown_role")

    # -- planner ---------------------------------------------------------
    def _plan(self, ctx: DecisionContext) -> Decision:
        policy = ctx.skin["policy"]
        planner = ctx.skin["planner"]
        refine = bool(ctx.flags.get("refine"))
        if (not ctx.evidence or refine) and ctx.searches < int(policy["max_searches"]):
            query = ctx.query
            if refine:
                extra = ctx.flags.get("refine_keywords") or []
                if extra:
                    query = query + " " + " ".join(str(k) for k in extra)
            args = {"query": query}
            if "top_k" in self._param_names(ctx.skin, planner["search_tool"]):
                args["top_k"] = int(policy.get("top_k", 3))
            return Decision(action="call_tool", tool=planner["search_tool"], args=args, reason="search")

        compute = planner.get("compute")
        if compute and ctx.evidence and not ctx.flags.get("computed"):
            triggers = [str(k) for k in compute.get("trigger_keywords", [])]
            if any(k in ctx.query for k in triggers):
                args = self._compute_args(compute, ctx.evidence)
                if args is not None:
                    return Decision(action="call_tool", tool=compute["tool"], args=args, reason="compute")

        return Decision(action="answer", reason="evidence_ready")

    def _param_names(self, skin: Dict[str, Any], tool: str) -> List[str]:
        for entry in skin.get("tools", []):
            if entry.get("name") == tool:
                return list(entry.get("params", {}).keys())
        return []

    def _compute_args(self, compute: Dict[str, Any], evidence: List[dict]) -> Dict[str, Any] | None:
        if "args" in compute:
            return dict(compute["args"])
        template = compute.get("template")
        if not template:
            return None
        merged: Dict[str, Any] = {}
        for doc in evidence:
            for key, value in (doc.get("fields") or {}).items():
                merged.setdefault(key, value)
        expr = str(template).format_map(_SafeMap(merged))
        if "{" in expr:
            return None
        return {"expr": expr}

    # -- critic ----------------------------------------------------------
    def _critic(self, ctx: DecisionContext) -> Decision:
        policy = ctx.skin["policy"]
        score, missing, keywords = self.coverage(ctx.skin, ctx.query, ctx.evidence, ctx.observations)
        threshold = float(policy.get("coverage_threshold", 0.6))
        if score >= threshold:
            return Decision(action="pass", reason="coverage_ok", note={"coverage": round(score, 4)})
        if ctx.searches < int(policy["max_searches"]):
            return Decision(
                action="refine",
                reason="coverage_low",
                note={"coverage": round(score, 4), "missing": missing, "keywords": keywords},
            )
        return Decision(
            action="refuse",
            reason="insufficient_evidence",
            note={"coverage": round(score, 4), "missing": missing},
        )

    @staticmethod
    def coverage(
        skin: Dict[str, Any],
        query: str,
        evidence: List[dict],
        observations: List[dict],
    ) -> Tuple[float, List[str], List[str]]:
        """Fraction of *query-touched* aspects that the evidence covers."""

        aspects = skin.get("aspects", [])
        touched = [a for a in aspects if any(str(k) in query for k in a.get("keywords", []))]
        if not touched:
            return 0.0, [str(a.get("label", a.get("name"))) for a in aspects], []
        covered = 0
        missing: List[str] = []
        missing_keywords: List[str] = []
        for aspect in touched:
            keys = [str(k) for k in aspect.get("keywords", [])]
            doc_hit = False
            for doc in evidence:
                body = " ".join(
                    [str(doc.get("text", "")), " ".join(str(k) for k in doc.get("keywords", []))]
                )
                if any(k in body for k in keys):
                    doc_hit = True
                    break
            obs_hit = any(aspect.get("name") in (obs.get("covers") or []) for obs in observations)
            if doc_hit or obs_hit:
                covered += 1
            else:
                missing.append(str(aspect.get("label", aspect.get("name"))))
                missing_keywords.extend(keys)
        return covered / len(touched), missing, missing_keywords

    # -- writer ----------------------------------------------------------
    def _write(self, ctx: DecisionContext) -> Decision:
        skin = ctx.skin
        comp = skin.get("composer", {})
        policy = skin["policy"]
        min_score = float(policy.get("min_doc_score", 0.0))
        max_docs = int(policy.get("max_cited_docs", 2))
        docs = [d for d in ctx.evidence if float(d.get("score", 0.0)) >= min_score][:max_docs]
        if not docs:
            docs = ctx.evidence[:1]
        # A calculation reads fields from documents that may rank below the cut.
        # Those sources must still be cited, otherwise the compute line would
        # contain numbers no citation covers.
        compute_fields = self._compute_fields(skin)
        if compute_fields:
            cited = {str(d.get("id")) for d in docs}
            for doc in ctx.evidence:
                fields = doc.get("fields") or {}
                if any(name in fields for name in compute_fields) and str(doc.get("id")) not in cited:
                    docs.append(doc)
                    cited.add(str(doc.get("id")))

        merged: Dict[str, Any] = {}
        for doc in docs:
            for key, value in (doc.get("fields") or {}).items():
                merged.setdefault(key, value)

        sentences = [_best_sentence(ctx.query, str(d.get("text", ""))) for d in docs]
        evidence_lines = ["- " + s + "[" + str(d.get("id")) + "]" for s, d in zip(sentences, docs)]
        citations = "".join("[" + str(d.get("id")) + "]" for d in docs)
        levels = self._levels(docs) if comp.get("show_levels") else ""
        compute_line = self._compute_line(ctx.observations)

        headline = ""
        field_name = comp.get("headline_field")
        if field_name and field_name in merged:
            value = merged[field_name]
            if ctx.strict:
                headline = _fmt_exact(value)
            elif comp.get("round_headline"):
                headline = _fmt_gist(value)
            else:
                headline = _fmt_number(value)

        r_value = merged.get("r")
        stats_r = None
        for obs in ctx.observations:
            result = obs.get("result") or {}
            if "pearson_r" in result:
                stats_r = result["pearson_r"]
        # The hypothesis quotes the *literature* effect size; the computed value is
        # reported on its own line by the stats tool. Never attribute one to the other.
        r_used = r_value if r_value is not None else stats_r

        values: Dict[str, Any] = dict(merged)
        values.update(
            {
                "sentences": " ".join(sentences),
                "citations": citations,
                "evidence": comp.get("evidence_header", "") + "\n" + "\n".join(evidence_lines),
                "evidence_levels": levels,
                "compute_line": compute_line,
                "headline": headline,
                "r_used": _fmt_exact(r_used) if r_used is not None else "",
                "disclaimer": comp.get("disclaimer", ""),
                "n_docs": len(docs),
            }
        )
        hypothesis_tpl = comp.get("hypothesis_template")
        hypothesis = hypothesis_tpl.format_map(_SafeMap(values)) if hypothesis_tpl else ""
        if "{" in hypothesis:
            hypothesis = ""

        summary_tpl = comp.get("summary_template", "")
        summary = summary_tpl.format_map(_SafeMap(values)) if summary_tpl else ""
        if "{" in summary:
            summary = " ".join(sentences)

        body_tpl = comp.get(
            "answer_template",
            "{summary}\n\n{evidence}\n\n{compute_line}\n引用：{citations}\n\n提示：{disclaimer}",
        )
        body = body_tpl.format_map(_SafeMap({**values, "summary": summary, "hypothesis": hypothesis}))
        body = re.sub(r"\n{3,}", "\n\n", body).strip()
        return Decision(action="answer", text=body, reason="compose")

    @staticmethod
    def _compute_fields(skin: Dict[str, Any]) -> set:
        compute = (skin.get("planner") or {}).get("compute") or {}
        template = compute.get("template") or ""
        return {str(name) for name in re.findall(r"\{(\w+)\}", str(template))}

    @staticmethod
    def _levels(docs: List[dict]) -> str:
        parts = []
        for doc in docs:
            level = doc.get("level")
            if not level:
                continue
            year = doc.get("year")
            label = "[" + str(doc.get("id")) + "]"
            parts.append(str(level) + "（" + label + ("，" + str(year) if year else "") + "）")
        return "证据等级：" + "；".join(parts) if parts else ""

    @staticmethod
    def _compute_line(observations: List[dict]) -> str:
        for obs in reversed(observations):
            result = obs.get("result") or {}
            if "pearson_r" in result:
                return "计算：Pearson r=" + str(result["pearson_r"]) + "，n=" + str(result.get("n")) + \
                    "（" + str(obs.get("tool")) + "，" + str(result.get("dataset")) + "）"
            if "result" in result:
                expr = (obs.get("args") or {}).get("expr", "")
                return "计算：" + str(result["result"]) + "（" + str(obs.get("tool")) + "，表达式 " + str(expr) + "）"
        return ""
