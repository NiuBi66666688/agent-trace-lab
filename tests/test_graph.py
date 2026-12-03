"""State graph: routing, compile validation, loop protection."""

from __future__ import annotations

import pytest

from agentops.core.errors import GraphError
from agentops.core.graph import StateGraph, StepOutcome
from agentops.core.trace import TraceRecorder


class Box:
    def __init__(self, **kw):
        self.route = ""
        self.visits = 0
        for key, value in kw.items():
            setattr(self, key, value)


def _trace():
    return TraceRecorder(run_id="t", skin="test", query="q", seed=1, provider="none")


def test_conditional_routing_takes_the_branch():
    g = StateGraph("routing")
    g.add_node("entry", lambda s: StepOutcome("go"), agent="guard")
    g.add_node("yes", lambda s: StepOutcome("y"))
    g.add_node("no", lambda s: StepOutcome("n"))
    g.add_node("end", lambda s: StepOutcome("done"))
    g.set_entry("entry")
    g.set_finish("end")
    g.add_conditional_edge("entry", lambda s: s.route, {"a": "yes", "b": "no"})
    g.add_edge("yes", "end")
    g.add_edge("no", "end")
    compiled = g.compile()

    state = Box(route="a")
    result = compiled.run(state, _trace())
    assert result["path"] == ["entry", "yes", "end"]
    assert result["status"] == "ok"

    state = Box(route="b")
    result = compiled.run(state, _trace())
    assert result["path"] == ["entry", "no", "end"]


def test_unknown_router_key_fails_loudly():
    g = StateGraph("bad_router")
    g.add_node("entry", lambda s: StepOutcome("go"))
    g.add_node("end", lambda s: StepOutcome("done"))
    g.set_entry("entry")
    g.set_finish("end")
    g.add_conditional_edge("entry", lambda s: "nope", {"ok": "end"})
    with pytest.raises(GraphError):
        g.compile().run(Box(), _trace())


def test_compile_rejects_unreachable_node():
    g = StateGraph("unreachable")
    g.add_node("entry", lambda s: StepOutcome("go"))
    g.add_node("orphan", lambda s: StepOutcome("x"))
    g.add_node("end", lambda s: StepOutcome("done"))
    g.set_entry("entry")
    g.set_finish("end")
    g.add_edge("entry", "end")
    g.add_edge("orphan", "end")
    with pytest.raises(GraphError):
        g.compile()


def test_loop_is_stopped_by_visit_budget():
    g = StateGraph("loop")
    g.add_node("entry", lambda s: StepOutcome("go"))
    g.add_node("spinner", lambda s: StepOutcome("spin"))
    g.add_node("end", lambda s: StepOutcome("done"))
    g.set_entry("entry")
    g.set_finish("end")
    g.add_edge("entry", "spinner")
    g.add_conditional_edge("spinner", lambda s: s.route, {"again": "spinner", "done": "end"})
    compiled = g.compile()

    state = Box(route="again")
    trace = _trace()
    result = compiled.run(state, trace, max_steps=100, max_visits=3)
    assert result["status"] == "loop_detected"
    assert trace.steps[-1].action == "loop_detected"


def test_step_budget_is_enforced():
    g = StateGraph("budget")
    g.add_node("entry", lambda s: StepOutcome("go"))
    g.add_node("end", lambda s: StepOutcome("done"))
    g.set_entry("entry")
    g.set_finish("end")
    g.add_edge("entry", "end")
    trace = _trace()
    result = g.compile().run(Box(), trace, max_steps=1)
    assert result["status"] == "step_limit"
