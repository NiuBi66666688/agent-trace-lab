"""Tool registry.

A tool is a *declaration* plus a handler:

    name        what the planner sees
    description what the planner reads to decide when to use it
    params      a small JSON-schema-like dict used for validation
    permission  the capability class an agent must hold (read / compute / trade ...)

The registry is the only place that executes a handler. Everything goes through
one door, so validation, permission checks, timing and tracing cannot be skipped
by a careless node.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..core.errors import ToolError, ToolNotFoundError, ToolPermissionError

_TYPE_MAP: Dict[str, tuple] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


@dataclass(frozen=True)
class Param:
    type: str = "string"
    required: bool = True
    description: str = ""
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    max_length: Optional[int] = None
    max_items: Optional[int] = None
    enum: Optional[tuple] = None

    def spec(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"type": self.type, "required": self.required}
        if self.description:
            out["description"] = self.description
        for key in ("minimum", "maximum", "max_length", "max_items"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        if self.enum:
            out["enum"] = list(self.enum)
        return out


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    permission: str = "read"
    params: Dict[str, Param] = field(default_factory=dict)
    returns: str = "json"
    tags: tuple = ()

    def card(self) -> Dict[str, Any]:
        """Compact, prompt-ready description of the tool."""

        return {
            "name": self.name,
            "description": self.description,
            "permission": self.permission,
            "params": {k: v.spec() for k, v in self.params.items()},
        }


@dataclass
class ToolContext:
    skin_name: str
    corpus: Dict[str, List[dict]]
    data_dir: Path


def validate_args(spec: ToolSpec, args: Any) -> List[Dict[str, Any]]:
    """Return a list of field-level problems. Empty list means valid."""

    if not isinstance(args, dict):
        return [{"param": "<args>", "code": "not_object", "message": "arguments must be a JSON object"}]

    problems: List[Dict[str, Any]] = []
    for key in args:
        if key not in spec.params:
            problems.append(
                {
                    "param": key,
                    "code": "unknown_param",
                    "message": "unknown parameter; allowed: " + ", ".join(sorted(spec.params)),
                }
            )

    for name, param in spec.params.items():
        value = args.get(name)
        if value is None:
            if param.required:
                problems.append(
                    {"param": name, "code": "missing", "message": "required parameter is missing"}
                )
            continue
        expected = _TYPE_MAP.get(param.type, (object,))
        if param.type in ("integer", "number") and isinstance(value, bool):
            problems.append(
                {"param": name, "code": "type", "message": "expected " + param.type + ", got boolean"}
            )
            continue
        if not isinstance(value, expected):
            problems.append(
                {
                    "param": name,
                    "code": "type",
                    "message": "expected " + param.type + ", got " + type(value).__name__,
                }
            )
            continue
        if param.type in ("integer", "number"):
            if param.minimum is not None and value < param.minimum:
                problems.append(
                    {"param": name, "code": "range", "message": "must be >= " + str(param.minimum)}
                )
            if param.maximum is not None and value > param.maximum:
                problems.append(
                    {"param": name, "code": "range", "message": "must be <= " + str(param.maximum)}
                )
        if param.type == "string":
            if param.max_length is not None and len(value) > param.max_length:
                problems.append(
                    {
                        "param": name,
                        "code": "length",
                        "message": "must be <= " + str(param.max_length) + " chars",
                    }
                )
            if param.enum and value not in param.enum:
                problems.append(
                    {"param": name, "code": "enum", "message": "must be one of " + str(list(param.enum))}
                )
        if param.type == "array" and param.max_items is not None and len(value) > param.max_items:
            problems.append(
                {"param": name, "code": "length", "message": "at most " + str(param.max_items) + " items"}
            )
    return problems


def coerce_args(spec: ToolSpec, args: Any) -> Dict[str, Any]:
    """Best-effort repair used by the recovery node.

    Only type coercion and removal of unknown keys -- never invents values.
    """

    if not isinstance(args, dict):
        return {}
    fixed: Dict[str, Any] = {}
    for key, value in args.items():
        param = spec.params.get(key)
        if param is None:
            continue
        if param.type == "integer" and isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
            fixed[key] = int(value.strip())
        elif param.type == "number" and isinstance(value, str):
            try:
                fixed[key] = float(value.strip())
            except ValueError:
                fixed[key] = value
        elif param.type == "string" and not isinstance(value, str):
            fixed[key] = str(value)
        else:
            fixed[key] = value
    for name, param in spec.params.items():
        if name not in fixed and param.required and param.type == "string":
            # nothing to invent; leave it missing so validation still fails loudly
            pass
    return fixed


class ToolRegistry:
    def __init__(self, context: ToolContext) -> None:
        self.context = context
        self._specs: Dict[str, ToolSpec] = {}
        self._handlers: Dict[str, Callable[[Dict[str, Any], ToolContext], Any]] = {}

    # -- registration ----------------------------------------------------
    def register(self, spec: ToolSpec, handler: Callable[[Dict[str, Any], ToolContext], Any]) -> None:
        if spec.name in self._specs:
            raise ToolError("duplicate tool: " + spec.name)
        self._specs[spec.name] = spec
        self._handlers[spec.name] = handler

    def spec(self, name: str) -> Optional[ToolSpec]:
        return self._specs.get(name)

    def names(self) -> List[str]:
        return sorted(self._specs)

    def cards(self, allowed_permissions: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Only advertise tools the calling role may actually use."""

        cards = []
        for name in sorted(self._specs):
            spec = self._specs[name]
            if allowed_permissions is not None and spec.permission not in allowed_permissions:
                continue
            cards.append(spec.card())
        return cards

    # -- execution -------------------------------------------------------
    def call(
        self,
        name: str,
        args: Any,
        *,
        grants: List[str],
        trace: Any = None,
        role: str = "engine",
        attempt: int = 1,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        spec = self._specs.get(name)
        if spec is None:
            return self._fail(
                trace, role, name, args, "unknown_tool", "unknown tool: " + str(name), attempt, t0, ""
            )
        if spec.permission not in grants:
            return self._fail(
                trace,
                role,
                name,
                args,
                "permission_denied",
                "role '" + role + "' lacks permission '" + spec.permission + "'",
                attempt,
                t0,
                spec.permission,
            )
        problems = validate_args(spec, args)
        if problems:
            return self._fail(
                trace,
                role,
                name,
                args,
                "bad_args",
                "; ".join(p["param"] + ": " + p["message"] for p in problems),
                attempt,
                t0,
                spec.permission,
                problems=problems,
            )
        try:
            result = self._handlers[name](dict(args), self.context)
        except Exception as exc:  # noqa: BLE001 - surfaced as a typed failure
            return self._fail(
                trace, role, name, args, "tool_error", type(exc).__name__ + ": " + str(exc), attempt, t0, spec.permission
            )
        elapsed = (time.perf_counter() - t0) * 1000.0
        if trace is not None:
            trace.add_tool_call(
                role, name, args, True, "", "", attempt, elapsed, result, spec.permission
            )
        return {"ok": True, "code": "", "result": result, "error": "", "elapsed_ms": elapsed, "permission": spec.permission}

    def _fail(
        self,
        trace: Any,
        role: str,
        name: str,
        args: Any,
        code: str,
        error: str,
        attempt: int,
        t0: float,
        permission: str,
        problems: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        elapsed = (time.perf_counter() - t0) * 1000.0
        if trace is not None:
            trace.add_tool_call(role, name, args, False, code, error, attempt, elapsed, None, permission)
        return {
            "ok": False,
            "code": code,
            "error": error,
            "problems": problems or [],
            "result": None,
            "elapsed_ms": elapsed,
            "permission": permission,
        }


def build_registry(skin: Any) -> ToolRegistry:
    """Materialise the skin's declarative tool table into a registry."""

    from . import builtin

    factories = {
        "search": builtin.search_factory,
        "calc": builtin.calc_factory,
        "stats": builtin.stats_factory,
        "report": builtin.report_factory,
        "trade": builtin.trade_factory,
    }
    context = ToolContext(
        skin_name=skin.name,
        corpus=skin.corpora(),
        data_dir=skin.data_dir,
    )
    registry = ToolRegistry(context)
    for entry in skin.data["tools"]:
        impl = entry["impl"]
        if impl not in factories:
            raise ToolError("unknown tool impl: " + impl)
        params = {key: Param(**value) for key, value in entry.get("params", {}).items()}
        spec = ToolSpec(
            name=entry["name"],
            description=entry["description"],
            permission=entry.get("permission", "read"),
            params=params,
            returns=entry.get("returns", "json"),
            tags=tuple(entry.get("tags", ())),
        )
        registry.register(spec, factories[impl](skin, entry))
    return registry
