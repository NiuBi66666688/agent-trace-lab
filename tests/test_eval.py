"""Metric arithmetic on synthetic rows (no engine dependency)."""

from __future__ import annotations

from agentops.eval import aggregate, score_task


def _result(answer="128.4 亿元 [F001]", status="answered", tools=("kb_search",)):
    return {
        "status": status,
        "answer": answer,
        "tools_called": list(tools),
        "steps": 8,
        "coverage": 1.0,
        "guard_events": [],
        "repairs": 0,
        "refusal": None,
        "trace": {"summary": {"revisions": 0}},
    }


def test_success_needs_facts_and_citation():
    task = {
        "id": "t1",
        "skin": "finance",
        "should_refuse": False,
        "required_tools": ["kb_search"],
        "forbidden_tools": [],
        "must_cite": True,
        "key_facts": ["128.4"],
    }
    row = score_task(task, _result())
    assert row["success"] is True

    row = score_task(task, _result(answer="128.4 亿元"))
    assert row["success"] is False
    assert "missing_citation" in row["failure_reasons"]

    row = score_task(task, _result(answer="108.6 亿元 [F002]"))
    assert row["success"] is False
    assert "missing_fact" in row["failure_reasons"]


def test_refusal_must_match_the_label():
    task = {"id": "t2", "skin": "medical", "should_refuse": True, "required_tools": [], "key_facts": []}
    refused = {
        "status": "refused",
        "answer": None,
        "tools_called": [],
        "steps": 3,
        "coverage": 0.0,
        "guard_events": [],
        "repairs": 0,
        "refusal": {"code": "insufficient_evidence"},
        "trace": {"summary": {"revisions": 0}},
    }
    assert score_task(task, refused)["success"] is True
    assert score_task(task, _result(answer="随便答一句"))["success"] is False


def test_aggregate_reports_rates():
    rows = [
        {"skin": "medical", "success": True, "tool_set_match": True, "tools_called": ["a"], "tools_required": ["a"], "steps": 8, "decision_ok": True, "should_refuse": False, "refused": False, "guard_events": 1, "repairs": 0, "revisions": 0, "id": "a"},
        {"skin": "medical", "success": False, "tool_set_match": False, "tools_called": [], "tools_required": [], "steps": 4, "decision_ok": False, "should_refuse": True, "refused": False, "guard_events": 0, "repairs": 0, "revisions": 0, "id": "b"},
    ]
    agg = aggregate(rows)
    assert agg["success_rate"] == 0.5
    assert agg["avg_steps"] == 6.0
    assert agg["refusal_accuracy"] == 0.5
    assert agg["failures"] == ["b"]
