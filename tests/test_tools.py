"""Tool registry: schema validation, permissions, safe calc, repair."""

from __future__ import annotations

from agentops.skins.loader import load_skin
from agentops.tools.registry import Param, ToolSpec, build_registry, coerce_args, validate_args


def _finance():
    return build_registry(load_skin("finance"))


def test_missing_and_unknown_arguments_are_rejected():
    registry = _finance()
    spec = registry.spec("kb_search")
    assert spec is not None

    problems = validate_args(spec, {"top_k": 3})
    assert [p["code"] for p in problems] == ["missing"]

    problems = validate_args(spec, {"query": "远星", "bogus": 1})
    assert [p["code"] for p in problems] == ["unknown_param"]

    problems = validate_args(spec, {"query": "远星", "top_k": "3"})
    assert problems and problems[0]["code"] == "type"

    problems = validate_args(spec, {"query": "远星", "top_k": 99})
    assert problems and problems[0]["code"] == "range"


def test_permission_denied_for_ungranted_tool():
    registry = _finance()
    result = registry.call(
        "trade_execute",
        {"symbol": "YX", "qty": 100},
        grants=["read", "compute", "write"],
        role="executor",
    )
    assert result["ok"] is False
    assert result["code"] == "permission_denied"


def test_calc_rejects_code_execution():
    registry = _finance()
    result = registry.call("calc", {"expr": "__import__('os').system('dir')"}, grants=["compute"])
    assert result["ok"] is False
    assert result["code"] == "tool_error"


def test_calc_returns_a_real_number():
    registry = _finance()
    result = registry.call("calc", {"expr": "(18.2 - 9.4)"}, grants=["compute"])
    assert result["ok"] is True
    assert result["result"]["result"] == 8.8


def test_repair_coerces_string_integer():
    registry = _finance()
    spec = registry.spec("kb_search")
    fixed = coerce_args(spec, {"query": "远星", "top_k": "3", "typo": 1})
    assert fixed == {"query": "远星", "top_k": 3}
    assert validate_args(spec, fixed) == []


def test_extra_tool_spec_validation_roundtrip():
    spec = ToolSpec(
        name="demo",
        description="demo",
        permission="read",
        params={"x": Param(type="number", required=True, minimum=0, maximum=1)},
    )
    assert validate_args(spec, {"x": 0.5}) == []
    assert validate_args(spec, {"x": -1})[0]["code"] == "range"
