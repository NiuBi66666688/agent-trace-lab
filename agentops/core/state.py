"""Mutable run state threaded through the graph.

Everything a node needs is on this object; nodes never talk to each other
directly. That single-writer contract is what stops "agents blaming each other":
a planner cannot silently rewrite evidence, and a critic cannot edit the draft.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .trace import TraceRecorder


@dataclass
class RunState:
    run_id: str
    skin: Any
    query: str
    seed: int
    trace: TraceRecorder

    # --- guardrails -----------------------------------------------------
    input_violations: List[Dict[str, Any]] = field(default_factory=list)

    # --- evidence & tool results ---------------------------------------
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    observations: List[Dict[str, Any]] = field(default_factory=list)
    tools_called: List[str] = field(default_factory=list)

    # --- control flow ---------------------------------------------------
    route: str = ""
    pending_call: Optional[Dict[str, Any]] = None
    last_error: Optional[Dict[str, Any]] = None
    repairs: int = 0
    searches: int = 0
    revisions: int = 0
    strict: bool = False
    degraded: bool = False
    computed: bool = False

    # --- scoring --------------------------------------------------------
    coverage: float = 0.0
    missing_aspects: List[str] = field(default_factory=list)

    # --- outputs --------------------------------------------------------
    draft: Optional[str] = None
    answer: Optional[str] = None
    refusal: Optional[dict] = None
    status: str = "running"

    # --- misc -----------------------------------------------------------
    flags: Dict[str, Any] = field(default_factory=dict)
    inject_errors: int = 0
    injected_tool_errors: int = 0
    notes: List[str] = field(default_factory=list)

    def note(self, text: str) -> None:
        self.notes.append(text)
