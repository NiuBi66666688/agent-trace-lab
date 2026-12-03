"""Demo entry point.

    python -m agentops.demo --skin medical

Prints the full step-by-step execution (node, agent, action, tool calls, guard
events, answer) and writes reports/trace_<skin>.json.

Nothing here is measured or aggregated: the demo is for explaining the engine,
eval.py is for numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from .agents.runtime import AgentRuntime
from .skins.loader import list_skins, load_skin

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "agentops" / "bench" / "tasks.jsonl"
REPORTS = ROOT / "reports"


def _default_query(skin: str) -> str:
    if BENCH.exists():
        with BENCH.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                task = json.loads(line)
                if task.get("skin") == skin:
                    return str(task["query"])
    return "二甲双胍对2型糖尿病患者HbA1c的降幅是多少？"


def _fmt(value: Any, limit: int = 120) -> str:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    text = text.replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "..."


def render(result: Dict[str, Any], show_steps: bool = True) -> str:
    lines: List[str] = []
    trace = result["trace"]
    lines.append("=" * 78)
    lines.append("run_id=" + result["run_id"] + "   skin=" + result["skin"] + "   provider=" + trace["provider"])
    lines.append("query : " + result["query"])
    lines.append("=" * 78)
    if show_steps:
        lines.append("%-4s %-13s %-10s %-18s %s" % ("#", "node", "agent", "action", "detail"))
        for step in trace["steps"]:
            detail = step.get("detail") or {}
            brief = ", ".join(str(k) + "=" + _fmt(v, 40) for k, v in list(detail.items())[:3])
            lines.append(
                "%-4d %-13s %-10s %-18s %s"
                % (step["index"], step["node"], step["agent"], step["action"], _fmt(brief, 90))
            )
        lines.append("-" * 78)
        lines.append("tool calls:")
        if not trace["tool_calls"]:
            lines.append("  (none)")
        for call in trace["tool_calls"]:
            mark = "OK  " if call["ok"] else "FAIL"
            lines.append(
                "  %s %-18s attempt=%s %s"
                % (mark, call["tool"], call["attempt"], _fmt(call["args"], 70))
            )
            if not call["ok"]:
                lines.append("       -> " + str(call["code"]) + ": " + str(call["error"]))
        lines.append("guard events:")
        if not trace["guard_events"]:
            lines.append("  (none)")
        for event in trace["guard_events"]:
            lines.append(
                "  [%s/%s] %s: %s"
                % (event["stage"], event["severity"], event["code"], event["message"])
            )
        lines.append("-" * 78)
    if result["status"] == "refused" and result["refusal"]:
        lines.append("REFUSED [" + result["refusal"]["code"] + "]")
        lines.append(result["refusal"]["message"])
        if result["refusal"].get("guidance"):
            lines.append("guidance: " + result["refusal"]["guidance"])
    else:
        lines.append("ANSWER" + (" (degraded)" if result.get("degraded") else ""))
        lines.append(result["answer"] or "")
    summary = trace["summary"]
    lines.append("-" * 78)
    lines.append(
        "summary: status=%s steps=%d tools=%d failed_tools=%d guards=%d coverage=%.2f "
        "repairs=%d revisions=%d tokens(est)=%d wall=%.1fms"
        % (
            summary["status"],
            summary["steps"],
            summary["tool_calls"],
            summary["failed_tool_calls"],
            summary["guard_events"],
            result["coverage"],
            summary.get("repairs", 0),
            summary.get("revisions", 0),
            summary["tokens_estimated"],
            summary["wall_clock_ms"],
        )
    )
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentops.demo", description="offline multi-agent engine demo")
    parser.add_argument("--skin", default="medical", help="finance | medical | research | all")
    parser.add_argument("--query", default=None, help="override the demo query")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--inject-tool-error", type=int, default=0, help="corrupt the first N tool calls to show recovery")
    parser.add_argument("--out-dir", default=str(REPORTS))
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)

    skins = list_skins() if args.skin == "all" else [args.skin]
    unknown = [s for s in skins if s not in list_skins()]
    if unknown:
        print("unknown skin(s): " + ", ".join(unknown), file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    if not args.no_write:
        out_dir.mkdir(parents=True, exist_ok=True)

    failures = 0
    for skin_name in skins:
        load_skin(skin_name)
        query = args.query or _default_query(skin_name)
        runtime = AgentRuntime(skin_name, seed=args.seed, inject_tool_errors=args.inject_tool_error)
        result = runtime.run(query)
        print(render(result))
        if result["status"] == "error" or result["trace"]["summary"].get("graph_status") not in {"ok"}:
            failures += 1
        if not args.no_write:
            suffix = "_custom" if args.query else ""
            path = out_dir / ("trace_" + skin_name + suffix + ".json")
            path.write_text(json.dumps(result["trace"], ensure_ascii=False, indent=2), encoding="utf-8")
            print("trace -> " + str(path))
        print()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
