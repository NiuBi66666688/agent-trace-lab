"""Trace schema and determinism."""

from __future__ import annotations

import json

from agentops.agents.runtime import AgentRuntime


def test_trace_has_the_documented_fields():
    result = AgentRuntime("finance").run("远星科技2024年营业收入是多少？")
    trace = result["trace"]
    assert trace["schema"] == "agentops.trace/1"
    for key in ("run_id", "skin", "query", "seed", "provider", "steps", "tool_calls", "guard_events", "summary"):
        assert key in trace
    assert [step["index"] for step in trace["steps"]] == list(range(1, len(trace["steps"]) + 1))
    assert trace["summary"]["steps"] == len(trace["steps"])
    assert trace["summary"]["tokens_estimated"] > 0
    assert trace["tool_calls"][0]["ok"] is True
    assert trace["tool_calls"][0]["permission"] == "read"


def test_two_runs_are_identical_without_timings():
    runtime = AgentRuntime("medical")
    query = "二甲双胍对2型糖尿病患者HbA1c的降幅大概是几个百分点？"
    first = runtime.run(query)
    second = runtime.run(query)
    assert json.dumps(first["trace_stable"], ensure_ascii=False, sort_keys=True) == json.dumps(
        second["trace_stable"], ensure_ascii=False, sort_keys=True
    )
    assert first["trace"]["summary"]["wall_clock_ms"] != 0


def test_trace_json_is_serialisable():
    result = AgentRuntime("research").run("检索睡眠与工作记忆的文献并给出一个可检验假设")
    payload = json.dumps(result["trace"], ensure_ascii=False)
    assert len(payload) > 500
