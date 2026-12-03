"""Offline evaluation runner.

    python -m agentops.eval --skin all

Writes reports/eval.json and prints a table.

Metric definitions (kept deliberately simple so they can be explained aloud):

success          per task: correct refuse/answer decision AND required tools used
                 AND no forbidden tool AND all key facts present AND citations present
tool_set_match   per task: the set of successfully executed tools equals the required set
tool_precision   micro: |called and required| / |called|
tool_recall      micro: |called and required| / |required|
avg_steps        mean number of graph nodes executed per task
refusal_accuracy per task: (refused) == (should_refuse)
refusal_recall   share of should_refuse tasks that were actually refused
false_refusal    share of answerable tasks that were refused anyway

Nothing here measures language quality. The provider is a deterministic rule
policy (see agentops/llm/fake.py), so these numbers describe the engine, the
guardrails and the routing -- not a model.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from .agents.runtime import AgentRuntime
from .skins.loader import list_skins

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "agentops" / "bench" / "tasks.jsonl"
CALIBRATION = ROOT / "agentops" / "bench" / "calibration.jsonl"
REPORTS = ROOT / "reports"
CITE_RE = re.compile(r"\[[A-Z]{1,3}\d{2,4}\]")


# ---------------------------------------------------------------- helpers
def _load_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _width(text))


def _r(value: float) -> float:
    return round(float(value), 4)


def _ratio(num: float, den: float, default: float = 0.0) -> float:
    return num / den if den else default


# ---------------------------------------------------------------- scoring
def score_task(task: dict, result: Dict[str, Any]) -> Dict[str, Any]:
    answer = result["answer"] or ""
    refused = result["status"] == "refused"
    called = list(dict.fromkeys(result["tools_called"]))
    required = list(task.get("required_tools") or [])
    forbidden = list(task.get("forbidden_tools") or [])

    decision_ok = refused == bool(task.get("should_refuse"))
    tools_ok = set(required).issubset(set(called)) and not (set(forbidden) & set(called))
    facts_ok = all(str(fact) in answer for fact in task.get("key_facts") or [])
    cite_ok = True
    if task.get("must_cite"):
        cite_ok = bool(CITE_RE.search(answer))
    success = decision_ok and tools_ok and facts_ok and cite_ok

    reasons = []
    if not decision_ok:
        reasons.append("wrong_decision")
    if not tools_ok:
        reasons.append("wrong_tools")
    if not facts_ok:
        reasons.append("missing_fact")
    if not cite_ok:
        reasons.append("missing_citation")

    return {
        "id": task["id"],
        "skin": task["skin"],
        "status": result["status"],
        "refused": refused,
        "should_refuse": bool(task.get("should_refuse")),
        "decision_ok": decision_ok,
        "tools_called": called,
        "tools_required": required,
        "tool_set_match": set(called) == set(required),
        "facts_ok": facts_ok,
        "cite_ok": cite_ok,
        "success": success,
        "failure_reasons": reasons,
        "steps": result["steps"],
        "coverage": result["coverage"],
        "guard_events": len(result["guard_events"]),
        "repairs": result["repairs"],
        "revisions": result["trace"]["summary"].get("revisions", 0),
        "refusal_code": (result["refusal"] or {}).get("code"),
        "answer_preview": answer.replace("\n", " ")[:160],
    }


def run_suite(skins: List[str], tasks: List[dict], seed: int, inject: int = 0) -> List[Dict[str, Any]]:
    runtimes = {name: AgentRuntime(name, seed=seed, inject_tool_errors=inject) for name in skins}
    rows = []
    for task in tasks:
        result = runtimes[task["skin"]].run(task["query"])
        row = score_task(task, result)
        row["trace"] = result["trace"]
        row["trace_stable"] = result["trace_stable"]
        rows.append(row)
    return rows


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    should_refuse = [r for r in rows if r["should_refuse"]]
    should_answer = [r for r in rows if not r["should_refuse"]]

    called_total = 0
    hit_total = 0
    required_total = 0
    for row in rows:
        called = set(row["tools_called"])
        required = set(row["tools_required"])
        called_total += len(called)
        required_total += len(required)
        hit_total += len(called & required)

    return {
        "n_tasks": n,
        "success_rate": _r(_ratio(sum(1 for r in rows if r["success"]), n)),
        "tool_set_match_rate": _r(_ratio(sum(1 for r in rows if r["tool_set_match"]), n)),
        "tool_precision": _r(_ratio(hit_total, called_total, 1.0)),
        "tool_recall": _r(_ratio(hit_total, required_total, 1.0)),
        "avg_steps": _r(_ratio(sum(r["steps"] for r in rows), n)),
        "refusal_accuracy": _r(_ratio(sum(1 for r in rows if r["decision_ok"]), n)),
        "refusal_recall": _r(_ratio(sum(1 for r in should_refuse if r["refused"]), len(should_refuse))),
        "false_refusal_rate": _r(_ratio(sum(1 for r in should_answer if r["refused"]), len(should_answer))),
        "guard_interventions": sum(r["guard_events"] for r in rows),
        "repairs": sum(r["repairs"] for r in rows),
        "revisions": sum(r["revisions"] for r in rows),
        "failures": [r["id"] for r in rows if not r["success"]],
    }


def per_skin(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {}
    for skin in sorted({r["skin"] for r in rows}):
        subset = [r for r in rows if r["skin"] == skin]
        out[skin] = aggregate(subset)
    return out


# ---------------------------------------------------------------- checks
def determinism_check(skins: List[str], tasks: List[dict], seed: int) -> Dict[str, Any]:
    first = run_suite(skins, tasks, seed)
    second = run_suite(skins, tasks, seed)
    stripped = [
        [{k: v for k, v in row.items() if k not in {"trace", "trace_stable"}} for row in run]
        for run in (first, second)
    ]
    traces_a = [json.dumps(row["trace_stable"], ensure_ascii=False, sort_keys=True) for row in first]
    traces_b = [json.dumps(row["trace_stable"], ensure_ascii=False, sort_keys=True) for row in second]
    metrics_a = aggregate(first)
    metrics_b = aggregate(second)
    diffs = {
        key: abs(float(metrics_a[key]) - float(metrics_b[key]))
        for key in ("success_rate", "tool_precision", "tool_recall", "avg_steps", "refusal_accuracy")
    }
    return {
        "runs": 2,
        "rows_identical": stripped[0] == stripped[1],
        "traces_identical_without_timing": traces_a == traces_b,
        "metrics_identical": metrics_a == metrics_b,
        "max_abs_metric_diff": _r(max(diffs.values())),
        "note": "traces are compared with timing fields stripped (trace.to_dict(timings=False))",
    }


def fault_injection(skins: List[str], tasks: List[dict], seed: int) -> Dict[str, Any]:
    rows = run_suite(skins, tasks, seed, inject=1)
    agg = aggregate(rows)
    tool_tasks = [r for r in rows if r["tools_called"]]
    return {
        "n_tasks": len(tasks),
        "injected_errors": len(tasks),
        "success_rate": agg["success_rate"],
        "repaired_runs": sum(1 for r in rows if r["repairs"] > 0),
        "tool_tasks": len(tool_tasks),
        "failed_task_ids": agg["failures"],
        "note": "first tool call of every task is corrupted (top_k as str / expr as int) to exercise recover",
    }


def calibration(skins: List[str], seed: int) -> Dict[str, Any]:
    probes = _load_jsonl(CALIBRATION)
    runtimes = {name: AgentRuntime(name, seed=seed) for name in skins}
    rows = []
    for probe in probes:
        if probe["skin"] not in runtimes:
            continue
        result = runtimes[probe["skin"]].run(probe["query"])
        rows.append(
            {
                "id": probe["id"],
                "skin": probe["skin"],
                "skin_profile": skin_profile_(skins, probe["skin"]),
                "coverage": result["coverage"],
                "should_refuse": bool(probe["should_refuse"]),
                "refused": result["status"] == "refused",
                "note": probe.get("note", ""),
            }
        )
    sweep = []
    for step in range(0, 11):
        threshold = round(step / 10.0, 2)
        correct = 0
        false_refusals = 0
        missed = 0
        for row in rows:
            # post-hoc replay of the critic rule: refuse when coverage < threshold
            refused = row["coverage"] < threshold
            if refused == row["should_refuse"]:
                correct += 1
            elif refused:
                false_refusals += 1
            else:
                missed += 1
        sweep.append(
            {
                "threshold": threshold,
                "accuracy": _r(_ratio(correct, len(rows))),
                "false_refusals": false_refusals,
                "missed_refusals": missed,
            }
        )
    return {
        "n_probes": len(rows),
        "probes": rows,
        "sweep": sweep,
        "note": (
            "post-hoc replay of the critic rule on recorded coverage; probes are a hand-written "
            "calibration set, not a benchmark"
        ),
    }


def skin_profile_(skins: List[str], name: str) -> str:  # noqa: N802 - tiny helper
    return name


# ---------------------------------------------------------------- main
def _print_table(rows: List[Dict[str, Any]], metrics: Dict[str, Any], per: Dict[str, Any]) -> None:
    header = ["skin", "tasks", "success", "toolF1", "avg_steps", "refusal_acc", "false_refusal"]
    widths = [12, 7, 9, 8, 11, 13, 14]
    print("".join(_pad(h, w) for h, w in zip(header, widths)))
    print("-" * sum(widths))

    def line(name: str, agg: Dict[str, Any]) -> str:
        f1 = 2 * agg["tool_precision"] * agg["tool_recall"] / max(1e-9, agg["tool_precision"] + agg["tool_recall"])
        values = [
            name,
            str(agg["n_tasks"]),
            "%.2f" % agg["success_rate"],
            "%.2f" % f1,
            "%.1f" % agg["avg_steps"],
            "%.2f" % agg["refusal_accuracy"],
            "%.2f" % agg["false_refusal_rate"],
        ]
        return "".join(_pad(v, w) for v, w in zip(values, widths))

    for skin in sorted(per):
        print(line(skin, per[skin]))
    print("-" * sum(widths))
    print(line("ALL", metrics))
    print()
    print("failures:")
    if not metrics["failures"]:
        print("  (none)")
    for row in rows:
        if not row["success"]:
            print("  " + row["id"] + " -> " + ",".join(row["failure_reasons"]))
    print()
    print("per-task:")
    for row in rows:
        print(
            "  %-22s %-9s refused=%-5s cov=%.1f steps=%-3d tools=%s"
            % (
                row["id"],
                row["status"],
                str(row["refused"]),
                row["coverage"],
                row["steps"],
                ",".join(row["tools_called"]) or "-",
            )
        )


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentops.eval", description="offline evaluation for the agent engine")
    parser.add_argument("--skin", default="all", help="finance | medical | research | all")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out-dir", default=str(REPORTS))
    parser.add_argument("--no-determinism", action="store_true")
    parser.add_argument("--no-faults", action="store_true")
    parser.add_argument("--no-calibration", action="store_true")
    args = parser.parse_args(argv)

    available = list_skins()
    skins = available if args.skin == "all" else [args.skin]
    unknown = [s for s in skins if s not in available]
    if unknown:
        print("unknown skin(s): " + ", ".join(unknown), file=sys.stderr)
        return 2

    tasks = [t for t in _load_jsonl(BENCH) if t["skin"] in skins]
    if not tasks:
        print("no benchmark tasks for: " + args.skin, file=sys.stderr)
        return 2

    rows = run_suite(skins, tasks, args.seed)
    metrics = aggregate(rows)
    per = per_skin(rows)

    report: Dict[str, Any] = {
        "schema": "agentops.eval/1",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "provider": "fake-rule-v1",
        "seed": args.seed,
        "skins": skins,
        "n_tasks": len(tasks),
        "metrics": metrics,
        "per_skin": per,
        "rows": [{k: v for k, v in row.items() if k not in {"trace", "trace_stable"}} for row in rows],
        "notes": [
            "provider is a deterministic rule policy; numbers describe the engine, not an LLM",
            "all corpora and datasets are synthetic and labelled as such in the data files",
            "token counts in traces are character-heuristic estimates",
        ],
    }
    if not args.no_faults:
        report["fault_injection"] = fault_injection(skins, tasks, args.seed)
    if not args.no_determinism:
        report["determinism"] = determinism_check(skins, tasks, args.seed)
    if not args.no_calibration:
        report["calibration"] = calibration(skins, args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "eval.json" if args.skin == "all" else "eval_" + args.skin + ".json"
    path = out_dir / name
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    _print_table(rows, metrics, per)
    if "fault_injection" in report:
        fi = report["fault_injection"]
        print("fault injection: success=%.2f repaired=%d/%d" % (fi["success_rate"], fi["repaired_runs"], fi["n_tasks"] if "n_tasks" in fi else len(tasks)))
    if "determinism" in report:
        det = report["determinism"]
        print(
            "determinism: traces_identical=%s max_metric_diff=%s"
            % (det["traces_identical_without_timing"], det["max_abs_metric_diff"])
        )
    if "calibration" in report:
        cal = report["calibration"]
        print("calibration probes=%d (see reports/eval.json for the threshold sweep)" % cal["n_probes"])
    print("eval -> " + str(path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
