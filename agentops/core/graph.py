"""A minimal, explicit state-graph engine.

Why not LangGraph?
------------------
LangGraph is a good tool, but here the graph *is* the teachable artifact: we need
compile-time validation, a hard step budget, loop detection and per-step tracing
that can be explained line by line. The API surface is deliberately close to
LangGraph's (nodes / edges / conditional edges / compile / invoke) so swapping in
LangGraph is a mechanical change -- see docs/02_design for the mapping table.

Semantics
---------
* A node is fn(state) -> StepOutcome | None.
* A node may force the next hop with StepOutcome.goto.
* Otherwise the graph resolves: conditional router (if any) then plain edge.
* finish is a real node; it is executed and then the loop stops.
* max_steps and max_visits are hard stops. They protect against a router that
  oscillates, which is the most common multi-agent failure mode.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .errors import GraphError
from .trace import TraceRecorder


@dataclass
class StepOutcome:
    """What a node returns to the scheduler."""

    action: str = "step"
    detail: Dict[str, Any] = field(default_factory=dict)
    outputs: Dict[str, Any] = field(default_factory=dict)
    goto: Optional[str] = None
    prompt_text: str = ""
    response_text: str = ""


NodeFn = Callable[[Any], Optional[StepOutcome]]
RouterFn = Callable[[Any], str]


@dataclass
class Node:
    name: str
    fn: NodeFn
    agent: str = "engine"
    description: str = ""


class StateGraph:
    """Builder for a directed graph with conditional routing."""

    def __init__(self, name: str = "graph") -> None:
        self.name = name
        self.nodes: Dict[str, Node] = {}
        self.edges: Dict[str, str] = {}
        self.routers: Dict[str, RouterFn] = {}
        self.branches: Dict[str, Dict[str, str]] = {}
        self.entry: Optional[str] = None
        self.finish: Optional[str] = None

    # -- builder API -----------------------------------------------------
    def add_node(self, name: str, fn: NodeFn, agent: str = "engine", description: str = "") -> "StateGraph":
        if name in self.nodes:
            raise GraphError("duplicate node: " + name)
        self.nodes[name] = Node(name=name, fn=fn, agent=agent, description=description)
        return self

    def add_edge(self, src: str, dst: str) -> "StateGraph":
        if src in self.routers:
            raise GraphError("node " + src + " already has a conditional edge")
        self.edges[src] = dst
        return self

    def add_conditional_edge(self, src: str, router: RouterFn, branches: Dict[str, str]) -> "StateGraph":
        if src in self.edges:
            raise GraphError("node " + src + " already has a plain edge")
        if not branches:
            raise GraphError("conditional edge on " + src + " needs at least one branch")
        self.routers[src] = router
        self.branches[src] = dict(branches)
        return self

    def set_entry(self, name: str) -> "StateGraph":
        self.entry = name
        return self

    def set_finish(self, name: str) -> "StateGraph":
        self.finish = name
        return self

    # -- validation ------------------------------------------------------
    def _validate(self) -> None:
        if not self.nodes:
            raise GraphError("graph has no nodes")
        if self.entry is None:
            raise GraphError("entry node is not set")
        if self.finish is None:
            raise GraphError("finish node is not set")
        for name, node in self.nodes.items():
            if node.name != name:
                raise GraphError("node key mismatch: " + name)
        if self.entry not in self.nodes:
            raise GraphError("entry node missing: " + self.entry)
        if self.finish not in self.nodes:
            raise GraphError("finish node missing: " + self.finish)

        for src, dst in self.edges.items():
            self._check_src(src)
            if dst not in self.nodes:
                raise GraphError("edge " + src + "->" + dst + " points to an unknown node")
        for src, branches in self.branches.items():
            self._check_src(src)
            for key, dst in branches.items():
                if dst not in self.nodes:
                    raise GraphError("branch " + src + "[" + key + "] points to an unknown node: " + dst)

        # Every node except the finish node must be routable.
        for name in self.nodes:
            if name == self.finish:
                continue
            if name not in self.edges and name not in self.branches:
                raise GraphError("node " + name + " has no outgoing edge")

        # Reachability check from the entry node.
        seen = {self.entry}
        stack = [self.entry]
        while stack:
            cur = stack.pop()
            nxt: List[str] = []
            if cur in self.edges:
                nxt.append(self.edges[cur])
            if cur in self.branches:
                nxt.extend(self.branches[cur].values())
            for node in nxt:
                if node not in seen:
                    seen.add(node)
                    stack.append(node)
        unreachable = sorted(set(self.nodes) - seen)
        if unreachable:
            raise GraphError("unreachable nodes: " + str(unreachable))

    def _check_src(self, src: str) -> None:
        if src not in self.nodes:
            raise GraphError("edge source is not a node: " + src)

    # -- compile ---------------------------------------------------------
    def compile(self) -> "CompiledGraph":
        self._validate()
        return CompiledGraph(self)

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "entry": self.entry,
            "finish": self.finish,
            "nodes": [
                {"name": n.name, "agent": n.agent, "description": n.description}
                for n in self.nodes.values()
            ],
            "edges": dict(self.edges),
            "conditional": {k: dict(v) for k, v in self.branches.items()},
        }


class CompiledGraph:
    """Executable form of a StateGraph."""

    def __init__(self, graph: StateGraph) -> None:
        self.graph = graph

    def run(
        self,
        state: Any,
        trace: TraceRecorder,
        max_steps: int = 32,
        max_visits: int = 8,
    ) -> Dict[str, Any]:
        g = self.graph
        assert g.entry is not None and g.finish is not None
        cur: str = g.entry
        steps = 0
        visits: Dict[str, int] = {}
        path: List[str] = []
        status = "ok"

        while True:
            if steps >= max_steps:
                status = "step_limit"
                trace.add_step("__limit__", "engine", "step_limit", {"max_steps": max_steps})
                break
            node = g.nodes[cur]
            visits[cur] = visits.get(cur, 0) + 1
            if visits[cur] > max_visits:
                status = "loop_detected"
                trace.add_step(
                    "__limit__",
                    "engine",
                    "loop_detected",
                    {"node": cur, "visits": visits[cur], "max_visits": max_visits},
                )
                break

            path.append(cur)
            t0 = time.perf_counter()
            outcome = node.fn(state) or StepOutcome()
            elapsed = (time.perf_counter() - t0) * 1000.0
            trace.add_step(
                node=cur,
                agent=node.agent,
                action=outcome.action,
                detail=outcome.detail,
                outputs=outcome.outputs,
                elapsed_ms=elapsed,
                prompt_text=outcome.prompt_text,
                response_text=outcome.response_text,
            )
            steps += 1

            if cur == g.finish:
                break

            if outcome.goto is not None:
                if outcome.goto not in g.nodes:
                    raise GraphError("node " + cur + " forced an unknown target: " + outcome.goto)
                nxt = outcome.goto
            else:
                nxt = self._resolve(cur, state)

            cur = nxt

        return {"status": status, "steps": steps, "path": path, "step_limit_hit": status == "step_limit"}

    def _resolve(self, cur: str, state: Any) -> str:
        g = self.graph
        if cur in g.routers:
            key = g.routers[cur](state)
            mapping = g.branches[cur]
            if key not in mapping:
                raise GraphError("router of " + cur + " returned unknown key: " + str(key))
            return mapping[key]
        if cur in g.edges:
            return g.edges[cur]
        raise GraphError("node " + cur + " has no outgoing route")
