"""The runtime: agent roles + graph wiring + one run() entry point.

Roles and their least-privilege grants
--------------------------------------
guard     input/output policy, no tools
planner   proposes the next action, read-only tools
executor  the only role that executes tools (read/compute/write)
critic    judges evidence coverage, no tools
writer    composes the answer from evidence, no tools

Hand-off contract (this is how "agents blaming each other" is prevented):
each role may only *read* the shared state and write its own field. The planner
cannot write evidence, the writer cannot write tool results, the critic cannot
edit the draft. Every hand-off is a typed decision recorded in the trace.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional

from ..core.graph import CompiledGraph, StateGraph, StepOutcome
from ..core.state import RunState
from ..core.trace import TraceRecorder
from ..guard.guards import InputGuard, OutputGuard, strip_ungrounded
from ..llm.base import DecisionContext
from ..llm.fake import FakeProvider, _SafeMap
from ..skins.loader import Skin, load_skin
from ..tools.registry import ToolRegistry, build_registry, coerce_args

ROLE_GRANTS = {
    "planner": ["read"],
    "executor": None,  # meaning: use the skin permission list
    "critic": [],
    "writer": [],
    "guard": [],
}


class AgentRuntime:
    """One engine, N skins. All differences live in the skin config."""

    def __init__(
        self,
        skin: str | Skin,
        provider: Any = None,
        seed: int = 7,
        inject_tool_errors: int = 0,
        tool_registry: Optional[ToolRegistry] = None,
    ) -> None:
        self.skin: Skin = load_skin(skin) if isinstance(skin, str) else skin
        self.provider = provider or FakeProvider(seed=seed)
        self.seed = seed
        self.registry = tool_registry or build_registry(self.skin)
        self.input_guard = InputGuard(self.skin.guards.get("input", {}))
        self.output_guard = OutputGuard(self.skin.guards.get("output", {}))
        self.inject_tool_errors = inject_tool_errors
        self.graph: CompiledGraph = self._build_graph()

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    @property
    def graph_spec(self) -> Dict[str, Any]:
        return self.graph.graph.describe()

    def run(self, query: str, run_id: Optional[str] = None) -> Dict[str, Any]:
        digest = hashlib.sha256((self.skin.name + "|" + query + "|" + str(self.seed)).encode("utf-8"))
        run_id = run_id or digest.hexdigest()[:10]
        trace = TraceRecorder(
            run_id=run_id,
            skin=self.skin.name,
            query=query,
            seed=self.seed,
            provider=getattr(self.provider, "name", type(self.provider).__name__),
        )
        state = RunState(
            run_id=run_id,
            skin=self.skin,
            query=query,
            seed=self.seed,
            trace=trace,
            inject_errors=self.inject_tool_errors,
        )
        outcome = self.graph.run(state, trace, max_steps=int(self.skin.policy("max_steps", 32)))
        if state.status == "running":
            state.status = "error"
        trace.finish(
            status=state.status,
            answer=state.answer,
            refusal=state.refusal,
            extra={
                "coverage": round(state.coverage, 4),
                "repairs": state.repairs,
                "revisions": state.revisions,
                "degraded": state.degraded,
                "graph_status": outcome["status"],
                "visited_nodes": outcome["steps"],
            },
        )
        return {
            "run_id": run_id,
            "skin": self.skin.name,
            "query": query,
            "status": state.status,
            "answer": state.answer,
            "refusal": state.refusal,
            "coverage": round(state.coverage, 4),
            "steps": len(trace.steps),
            "path": outcome["path"],
            "tools_called": list(state.tools_called),
            "tool_calls": trace.tool_calls,
            "guard_events": trace.guard_events,
            "degraded": state.degraded,
            "repairs": state.repairs,
            "trace": trace.to_dict(),
            "trace_stable": trace.to_dict(timings=False),
            "trace_text": trace.dumps(),
        }

    # ------------------------------------------------------------------
    # graph
    # ------------------------------------------------------------------
    def _build_graph(self) -> CompiledGraph:
        name = "agentops-" + self.skin.name
        g = StateGraph(name=name)
        g.add_node("intake", self._node_intake, agent="guard", description="input guard")
        g.add_node("planner", self._node_planner, agent="planner", description="propose next action")
        g.add_node("executor", self._node_executor, agent="executor", description="validated tool call")
        g.add_node("recover", self._node_recover, agent="executor", description="repair or degrade")
        g.add_node("critic", self._node_critic, agent="critic", description="evidence coverage check")
        g.add_node("writer", self._node_writer, agent="writer", description="compose answer")
        g.add_node("output_guard", self._node_output_guard, agent="guard", description="output guard")
        g.add_node("refuse", self._node_refuse, agent="guard", description="terminate with refusal")
        g.add_node("finalize", self._node_finalize, agent="engine", description="close trace")
        g.set_entry("intake")
        g.set_finish("finalize")

        g.add_conditional_edge("intake", _route, {"planner": "planner", "refuse": "refuse"})
        g.add_conditional_edge("planner", _route, {"tool": "executor", "critic": "critic", "refuse": "refuse"})
        g.add_conditional_edge("executor", _route, {"planner": "planner", "recover": "recover"})
        g.add_conditional_edge("recover", _route, {"tool": "executor", "planner": "planner", "refuse": "refuse"})
        g.add_conditional_edge("critic", _route, {"writer": "writer", "planner": "planner", "refuse": "refuse"})
        g.add_conditional_edge("writer", _route, {"guard": "output_guard"})
        g.add_conditional_edge(
            "output_guard", _route, {"finalize": "finalize", "writer": "writer", "refuse": "refuse"}
        )
        g.add_edge("refuse", "finalize")
        return g.compile()

    # ------------------------------------------------------------------
    # nodes
    # ------------------------------------------------------------------
    def _node_intake(self, state: RunState) -> StepOutcome:
        violations = self.input_guard.check(state.query)
        state.input_violations = violations
        for v in violations:
            state.trace.add_guard(v["stage"], v["code"], v["severity"], v["message"], v["detail"])
        blocks = [v for v in violations if v["severity"] == "block"]
        if blocks:
            state.refusal = self._refusal(
                "input_blocked", code=blocks[0]["code"], detail=blocks[0]["message"]
            )
            state.status = "refused"
            state.route = "refuse"
            return StepOutcome(
                action="guard_block",
                detail={"code": blocks[0]["code"], "violations": len(violations)},
                outputs={"refusal_code": blocks[0]["code"]},
            )
        state.route = "planner"
        return StepOutcome(action="guard_pass", detail={"violations": len(violations)})

    def _node_planner(self, state: RunState) -> StepOutcome:
        decision = self.provider.decide(self._ctx("planner", state))
        if decision.action == "call_tool":
            state.pending_call = {"tool": decision.tool, "args": decision.args, "attempt": 1}
            state.flags["refine"] = False
            state.route = "tool"
        elif decision.action == "answer":
            state.route = "critic"
        else:
            state.refusal = self._refusal("output_blocked", code="planner_refused")
            state.status = "refused"
            state.route = "refuse"
        return StepOutcome(
            action="plan_" + decision.action,
            detail={"reason": decision.reason, **decision.note},
            outputs={"tool": decision.tool, "args": decision.args} if decision.tool else {},
            response_text=json.dumps(decision.to_dict(), ensure_ascii=False),
        )

    def _node_executor(self, state: RunState) -> StepOutcome:
        call = state.pending_call or {}
        tool = call.get("tool")
        if not tool:
            state.route = "planner"
            return StepOutcome(action="no_pending_call")
        args = dict(call.get("args") or {})
        attempt = int(call.get("attempt", 1))
        if state.injected_tool_errors < state.inject_errors:
            args = _corrupt_args(args)
            state.injected_tool_errors += 1
        result = self.registry.call(
            tool,
            args,
            grants=self.skin.permissions,
            trace=state.trace,
            role="executor",
            attempt=attempt,
        )
        if result["ok"]:
            payload = result["result"] or {}
            state.tools_called.append(tool)
            if isinstance(payload.get("hits"), list):
                known = {d["id"] for d in state.evidence}
                for hit in payload["hits"]:
                    if hit.get("id") not in known:
                        state.evidence.append(hit)
                state.searches += 1
            else:
                state.observations.append(
                    {
                        "tool": tool,
                        "args": dict(call.get("args") or {}),
                        "result": payload,
                        "covers": self._covers(tool),
                    }
                )
                state.computed = True
                state.flags["computed"] = True
            state.pending_call = None
            state.route = "planner"
            return StepOutcome(
                action="tool_ok",
                detail={"tool": tool, "attempt": attempt},
                outputs=_outputs(payload),
            )

        state.last_error = {
            "tool": tool,
            "code": result["code"],
            "error": result["error"],
            "problems": result.get("problems", []),
        }
        state.flags["compute_failed"] = True if not state.computed else state.flags.get("compute_failed", False)
        state.route = "recover"
        return StepOutcome(action="tool_error", detail=state.last_error, outputs={"ok": False})

    def _node_recover(self, state: RunState) -> StepOutcome:
        err = state.last_error or {}
        call = state.pending_call or {}
        spec = self.registry.spec(err.get("tool", ""))
        max_repairs = int(self.skin.policy("max_repairs", 2))
        if (
            spec is not None
            and state.repairs < max_repairs
            and err.get("code") in {"bad_args", "tool_error"}
        ):
            fixed = coerce_args(spec, call.get("args") or {})
            state.repairs += 1
            state.pending_call = {
                "tool": err["tool"],
                "args": fixed,
                "attempt": int(call.get("attempt", 1)) + 1,
            }
            state.route = "tool"
            return StepOutcome(
                action="repair",
                detail={"code": err.get("code"), "repairs": state.repairs, "args": fixed},
            )
        if err.get("code") == "permission_denied":
            state.refusal = self._refusal("permission_denied", code="permission_denied", detail=err.get("error", ""))
            state.status = "refused"
            state.route = "refuse"
            return StepOutcome(action="refuse_permission", detail=err)
        if err.get("code") == "unknown_tool":
            state.refusal = self._refusal("output_blocked", code="unknown_tool", detail=err.get("error", ""))
            state.status = "refused"
            state.route = "refuse"
            return StepOutcome(action="refuse_unknown_tool", detail=err)
        state.degraded = True
        state.pending_call = None
        state.route = "planner"
        return StepOutcome(action="degrade", detail={"code": err.get("code"), "error": err.get("error")})

    def _node_critic(self, state: RunState) -> StepOutcome:
        decision = self.provider.decide(self._ctx("critic", state))
        note = decision.note or {}
        state.coverage = float(note.get("coverage", 0.0))
        if decision.action == "pass":
            state.route = "writer"
        elif decision.action == "refine":
            state.missing_aspects = list(note.get("missing", []))
            state.flags["refine"] = True
            state.flags["refine_keywords"] = list(note.get("keywords", []))
            state.route = "planner"
        else:
            missing = "、".join(str(m) for m in note.get("missing", [])) or "、".join(
                str(a.get("label")) for a in self.skin.aspects
            )
            state.refusal = self._refusal(
                "insufficient_evidence",
                code="insufficient_evidence",
                missing=missing,
                query=state.query,
            )
            state.status = "refused"
            state.route = "refuse"
        return StepOutcome(
            action="critic_" + decision.action,
            detail={"reason": decision.reason, **note},
            response_text=json.dumps(decision.to_dict(), ensure_ascii=False),
        )

    def _node_writer(self, state: RunState) -> StepOutcome:
        decision = self.provider.decide(self._ctx("writer", state))
        state.draft = decision.text
        state.route = "guard"
        return StepOutcome(
            action="draft",
            detail={"strict": state.strict, "chars": len(decision.text)},
            response_text=decision.text,
        )

    def _node_output_guard(self, state: RunState) -> StepOutcome:
        violations = self.output_guard.check(state.draft or "", state.evidence, state.observations)
        for v in violations:
            state.trace.add_guard(v["stage"], v["code"], v["severity"], v["message"], v["detail"])
        blocks = [v for v in violations if v["severity"] == "block"]
        max_revisions = int(self.skin.policy("max_revisions", 1))
        if not blocks:
            state.answer = state.draft
            state.status = "answered"
            state.route = "finalize"
            return StepOutcome(action="guard_pass", detail={"violations": len(violations)})

        codes = sorted({v["code"] for v in blocks})
        if "UNGROUNDED_NUMBER" in codes and state.revisions < max_revisions:
            state.revisions += 1
            state.strict = True
            state.route = "writer"
            return StepOutcome(action="guard_retry", detail={"codes": codes, "revisions": state.revisions})

        if set(codes) <= {"UNGROUNDED_NUMBER", "TOO_LONG"}:
            state.answer = strip_ungrounded(state.draft or "", state.evidence, state.observations)
            state.degraded = True
            state.status = "answered"
            state.route = "finalize"
            return StepOutcome(action="guard_degrade", detail={"codes": codes})

        state.refusal = self._refusal("output_blocked", code=",".join(codes))
        state.status = "refused"
        state.route = "refuse"
        return StepOutcome(action="guard_block", detail={"codes": codes})

    def _node_refuse(self, state: RunState) -> StepOutcome:
        if state.status != "refused":
            state.status = "refused"
        if state.refusal is None:
            state.refusal = self._refusal("output_blocked", code="unspecified")
        return StepOutcome(
            action="refuse",
            detail={"code": state.refusal.get("code")},
            outputs={"refusal": state.refusal.get("message", "")},
            response_text=state.refusal.get("message", ""),
        )

    def _node_finalize(self, state: RunState) -> StepOutcome:
        if state.status == "running":
            state.status = "answered" if state.answer else "error"
        return StepOutcome(action="finish", detail={"status": state.status})

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _ctx(self, role: str, state: RunState) -> DecisionContext:
        return DecisionContext(
            role=role,
            skin=self.skin.data,
            query=state.query,
            evidence=state.evidence,
            observations=state.observations,
            searches=state.searches,
            repairs=state.repairs,
            strict=state.strict,
            flags=state.flags,
        )

    def _covers(self, tool: str) -> List[str]:
        compute = (self.skin.data.get("planner") or {}).get("compute") or {}
        if compute.get("tool") == tool:
            return list(compute.get("covers", []))
        return []

    def _refusal(self, key: str, **fmt: Any) -> Dict[str, Any]:
        message_tpl = self.skin.refusal(key, key)
        guidance_tpl = self.skin.refusal_guidance(key, "")
        values = _SafeMap(fmt)
        message = message_tpl.format_map(values) if message_tpl else key
        guidance = guidance_tpl.format_map(values) if guidance_tpl else ""
        return {
            "code": str(fmt.get("code", key)),
            "reason": key,
            "message": message,
            "guidance": guidance,
        }


def _route(state: RunState) -> str:
    return state.route


def _outputs(payload: Any) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return {"result": payload}
    out: Dict[str, Any] = {}
    if "hits" in payload:
        out["n_hits"] = payload.get("n_hits")
        out["ids"] = [h.get("id") for h in payload.get("hits", [])]
        out["top_score"] = payload.get("top_score")
    else:
        out["result"] = payload
    return out


def _corrupt_args(args: Dict[str, Any]) -> Dict[str, Any]:
    """Fault injection used by --inject-tool-error and the recovery test."""

    bad = dict(args)
    if "top_k" in bad:
        bad["top_k"] = str(bad["top_k"])
    elif "expr" in bad:
        bad["expr"] = 123
    elif "x" in bad:
        bad["x"] = 1
    elif bad:
        key = next(iter(bad))
        bad[key] = [bad[key]]
    return bad


def run_task(skin: str, query: str, **kwargs: Any) -> Dict[str, Any]:
    """Convenience helper: build a runtime and run one query."""

    return AgentRuntime(skin, **kwargs).run(query)
