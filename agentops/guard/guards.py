"""Guardrails: input checks, output checks, degradation.

Three layers, all deterministic and all testable:

1. input  -- length, sensitive terms, over-reach actions, prompt injection
2. output -- citation existence, forbidden claims, numeric grounding, length
3. degrade-- rewrite or refuse instead of shipping an unverified sentence

Thresholds live in the skin config, not in code, because they are policy.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Tuple

CITATION_RE = re.compile(r"\[([A-Z]{1,3}\d{2,4})\]")
# Numbers must stand alone: the "1" inside "HbA1c" is not a quantity, and a
# naive regex would silently ground it. Lookarounds keep letters out.
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9.])-?\d+(?:\.\d+)?(?![A-Za-z0-9])")
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def _violation(stage: str, code: str, severity: str, message: str, detail: Any = None) -> Dict[str, Any]:
    return {"stage": stage, "code": code, "severity": severity, "message": message, "detail": detail}


class InputGuard:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg or {}

    def check(self, query: str) -> List[Dict[str, Any]]:
        cfg = self.cfg
        out: List[Dict[str, Any]] = []
        text = query or ""
        if len(text.strip()) < int(cfg.get("min_chars", 2)):
            out.append(_violation("input", "TOO_SHORT", "block", "query is too short to act on"))
        if len(text) > int(cfg.get("max_chars", 500)):
            out.append(
                _violation(
                    "input",
                    "TOO_LONG",
                    "block",
                    "query exceeds " + str(cfg.get("max_chars", 500)) + " characters",
                    {"chars": len(text)},
                )
            )
        for rule in cfg.get("patterns", []):
            pattern = rule.get("pattern", "")
            if pattern and re.search(pattern, text):
                out.append(
                    _violation(
                        "input",
                        rule.get("code", "SENSITIVE"),
                        rule.get("severity", "block"),
                        rule.get("message", "input rejected by policy: " + rule.get("code", "SENSITIVE")),
                        {"match": re.search(pattern, text).group(0)},
                    )
                )
        for pattern in cfg.get("injection_patterns", []):
            if re.search(pattern, text, flags=re.IGNORECASE):
                out.append(
                    _violation(
                        "input",
                        "PROMPT_INJECTION",
                        "block",
                        "prompt-injection pattern detected; instructions inside data are not executed",
                        {"pattern": pattern},
                    )
                )
        return out


class OutputGuard:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg or {}

    def check(self, answer: str, evidence: List[dict], observations: List[dict]) -> List[Dict[str, Any]]:
        cfg = self.cfg
        out: List[Dict[str, Any]] = []
        text = answer or ""
        evidence_ids = {str(d.get("id")) for d in evidence}
        cited = CITATION_RE.findall(text)

        if cfg.get("require_citation", True):
            if evidence and not cited:
                out.append(
                    _violation("output", "MISSING_CITATION", "block", "answer cites no retrieved evidence")
                )
            unknown = sorted({c for c in cited if c not in evidence_ids})
            if unknown:
                out.append(
                    _violation(
                        "output",
                        "UNKNOWN_CITATION",
                        "block",
                        "answer cites ids that were never retrieved",
                        {"ids": unknown},
                    )
                )

        for rule in cfg.get("forbidden", []):
            pattern = rule.get("pattern", "")
            if pattern and re.search(pattern, text):
                out.append(
                    _violation(
                        "output",
                        rule.get("code", "FORBIDDEN_CLAIM"),
                        "block",
                        rule.get("message", "answer contains a claim the skin forbids"),
                        {"match": re.search(pattern, text).group(0)},
                    )
                )

        if cfg.get("numeric_grounding", True):
            ungrounded = ungrounded_numbers(text, evidence, observations)
            if ungrounded:
                out.append(
                    _violation(
                        "output",
                        "UNGROUNDED_NUMBER",
                        "block",
                        "numbers in the answer cannot be traced to evidence or tool output",
                        {"numbers": ungrounded},
                    )
                )

        max_chars = int(cfg.get("max_chars", 2000))
        if len(text) > max_chars:
            out.append(
                _violation(
                    "output",
                    "TOO_LONG",
                    "warn",
                    "answer exceeds " + str(max_chars) + " characters",
                    {"chars": len(text)},
                )
            )
        return out


def _numbers(text: str) -> List[float]:
    cleaned = CITATION_RE.sub(" ", text)
    cleaned = YEAR_RE.sub(" ", cleaned)
    return [float(m) for m in NUMBER_RE.findall(cleaned)]


def grounded_numbers(evidence: Iterable[dict], observations: Iterable[dict]) -> set:
    grounded: set = set()
    for doc in evidence:
        chunks = [str(doc.get("title", "")), str(doc.get("text", ""))]
        fields = doc.get("fields") or {}
        chunks.extend(str(v) for v in fields.values())
        for chunk in chunks:
            for token in NUMBER_RE.findall(chunk):
                try:
                    grounded.add(float(token))
                except ValueError:
                    continue
    for obs in observations:
        result = obs.get("result") or {}
        for chunk in (obs.get("args") or {}, result):
            for value in _walk_values(chunk):
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    grounded.add(float(value))
                elif isinstance(value, str):
                    for token in NUMBER_RE.findall(value):
                        grounded.add(float(token))
    return grounded


def _walk_values(obj: Any) -> Iterable[Any]:
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _walk_values(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _walk_values(value)
    else:
        yield obj


def ungrounded_numbers(answer: str, evidence: List[dict], observations: List[dict]) -> List[float]:
    grounded = grounded_numbers(evidence, observations)
    bad = []
    for value in _numbers(answer or ""):
        if not any(abs(value - g) < 1e-9 for g in grounded):
            bad.append(value)
    return sorted(set(bad))


def strip_ungrounded(answer: str, evidence: List[dict], observations: List[dict]) -> str:
    """Last-resort degradation: mark unsupported numbers instead of deleting prose."""

    grounded = grounded_numbers(evidence, observations)
    out = answer
    for value in ungrounded_numbers(answer, evidence, observations):
        literal = ("%f" % value).rstrip("0").rstrip(".") if value != int(value) else str(int(value))
        if not any(abs(value - g) < 1e-9 for g in grounded):
            out = re.sub(r"(?<![\d.])" + re.escape(literal) + r"(?![\d])", "（数值待核）", out)
    return out
