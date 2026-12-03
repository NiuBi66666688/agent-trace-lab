"""Trace recorder: one JSON document per run, replayable and diffable.

Design notes
------------
* A trace is the primary debugging artifact. Every node transition, tool call and
  guardrail decision is written down with its own stable index.
* Token counts are *estimates* produced by estimate_tokens (a character
  heuristic). They are labelled estimated in the JSON summary so nobody mistakes
  them for a real tokenizer count.
* to_dict(timings=False) strips wall-clock values. That is what the determinism
  test compares: two runs of the same seed must be byte-identical apart from timings.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

SCHEMA = "agentops.trace/1"


def estimate_tokens(text: str) -> int:
    """Estimate BPE tokens from character counts.

    Assumption: one CJK character is roughly one token, while Latin text is
    roughly four characters per token. This is a heuristic, not a tokenizer.
    """

    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    rest = len(text) - cjk
    return max(1, int(round(cjk * 1.0 + rest / 4.0)))


@dataclass
class TraceStep:
    index: int
    node: str
    agent: str
    action: str
    detail: Dict[str, Any] = field(default_factory=dict)
    outputs: Dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0

    def to_dict(self, timings: bool = True) -> Dict[str, Any]:
        data = {
            "index": self.index,
            "node": self.node,
            "agent": self.agent,
            "action": self.action,
            "detail": self.detail,
            "outputs": self.outputs,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
        }
        if timings:
            data["elapsed_ms"] = round(self.elapsed_ms, 3)
        return data


class TraceRecorder:
    """Collects steps, tool calls and guardrail events for a single run."""

    def __init__(self, run_id: str, skin: str, query: str, seed: int, provider: str) -> None:
        self.run_id = run_id
        self.skin = skin
        self.query = query
        self.seed = seed
        self.provider = provider
        self.steps: List[TraceStep] = []
        self.tool_calls: List[Dict[str, Any]] = []
        self.guard_events: List[Dict[str, Any]] = []
        self.started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self._t0 = time.perf_counter()
        self.status = "running"
        self.summary: Dict[str, Any] = {}

    # -- writers ---------------------------------------------------------
    def add_step(
        self,
        node: str,
        agent: str,
        action: str,
        detail: Optional[Dict[str, Any]] = None,
        outputs: Optional[Dict[str, Any]] = None,
        elapsed_ms: float = 0.0,
        prompt_text: str = "",
        response_text: str = "",
    ) -> TraceStep:
        step = TraceStep(
            index=len(self.steps) + 1,
            node=node,
            agent=agent,
            action=action,
            detail=detail or {},
            outputs=outputs or {},
            elapsed_ms=elapsed_ms,
            tokens_in=estimate_tokens(prompt_text),
            tokens_out=estimate_tokens(response_text),
        )
        self.steps.append(step)
        return step

    def add_tool_call(
        self,
        role: str,
        name: str,
        args: Dict[str, Any],
        ok: bool,
        code: str = "",
        error: str = "",
        attempt: int = 1,
        elapsed_ms: float = 0.0,
        result_preview: Any = None,
        permission: str = "",
    ) -> None:
        self.tool_calls.append(
            {
                "role": role,
                "tool": name,
                "args": args,
                "permission": permission,
                "ok": ok,
                "code": code,
                "error": error,
                "attempt": attempt,
                "elapsed_ms": round(elapsed_ms, 3),
                "result_preview": _preview(result_preview),
            }
        )

    def add_guard(self, stage: str, code: str, severity: str, message: str, detail: Any = None) -> None:
        self.guard_events.append(
            {
                "stage": stage,
                "code": code,
                "severity": severity,
                "message": message,
                "detail": detail,
            }
        )

    # -- readers ---------------------------------------------------------
    @property
    def total_tokens(self) -> int:
        return sum(s.tokens_in + s.tokens_out for s in self.steps)

    def finish(
        self,
        status: str,
        answer: Optional[str],
        refusal: Optional[dict],
        extra: Optional[dict] = None,
    ) -> None:
        self.status = status
        self.summary = {
            "status": status,
            "steps": len(self.steps),
            "tool_calls": len(self.tool_calls),
            "failed_tool_calls": sum(1 for c in self.tool_calls if not c["ok"]),
            "guard_events": len(self.guard_events),
            "tokens_estimated": self.total_tokens,
            "tokens_note": "estimated by char heuristic, not a tokenizer",
            "answer_chars": len(answer or ""),
            "refusal_code": (refusal or {}).get("code"),
            "wall_clock_ms": round((time.perf_counter() - self._t0) * 1000, 3),
        }
        if extra:
            self.summary.update(extra)

    def to_dict(self, timings: bool = True) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "schema": SCHEMA,
            "run_id": self.run_id,
            "skin": self.skin,
            "query": self.query,
            "seed": self.seed,
            "provider": self.provider,
            "started_at": self.started_at,
            "status": self.status,
            "steps": [s.to_dict(timings) for s in self.steps],
            "tool_calls": [
                {k: v for k, v in call.items() if k != "elapsed_ms"} if not timings else call
                for call in self.tool_calls
            ],
            "guard_events": self.guard_events,
            "summary": self.summary,
        }
        if not timings:
            data.pop("started_at", None)
            data["summary"] = {k: v for k, v in data["summary"].items() if k != "wall_clock_ms"}
        return data

    def dumps(self, timings: bool = True, indent: int = 2) -> str:
        return json.dumps(self.to_dict(timings), ensure_ascii=False, indent=indent)


def _preview(value: Any, limit: int = 280) -> Any:
    """Keep traces small: strings are truncated, structures are kept shallow."""

    if value is None:
        return None
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "..."
    if isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, list):
        return [_preview(v, limit) for v in value[:5]]
    if isinstance(value, dict):
        out = {}
        for k, v in list(value.items())[:8]:
            out[k] = _preview(v, limit)
        return out
    return repr(value)[:limit]
