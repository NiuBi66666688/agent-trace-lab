"""The single seam between the engine and a model.

Everything an LLM is allowed to do is expressed as one decision:

    {"action": "call_tool", "tool": "kb_search", "args": {...}, "reason": "..."}
    {"action": "answer",    "text": "...", "reason": "..."}
    {"action": "refuse",    "reason": "insufficient_evidence"}
    {"action": "pass"|"refine"|"refuse", "reason": "..."}   # critic only

The engine -- not the model -- decides whether that decision is admissible
(schema, permissions, guards, step budget). That split is the whole point:
prompts are untrusted input, the graph is the trusted executor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol


@dataclass
class Decision:
    action: str
    tool: Optional[str] = None
    args: Dict[str, Any] = field(default_factory=dict)
    text: str = ""
    reason: str = ""
    note: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "tool": self.tool,
            "args": self.args,
            "text": self.text,
            "reason": self.reason,
            "note": self.note,
        }


@dataclass
class DecisionContext:
    role: str
    skin: Dict[str, Any]
    query: str
    evidence: List[dict] = field(default_factory=list)
    observations: List[dict] = field(default_factory=list)
    searches: int = 0
    repairs: int = 0
    strict: bool = False
    flags: Dict[str, Any] = field(default_factory=dict)


class Provider(Protocol):
    name: str

    def decide(self, ctx: DecisionContext) -> Decision:  # pragma: no cover - protocol
        ...
