"""Typed errors used across the engine.

Every error carries a stable code so that traces, guardrails and the repair
policy can branch on the code instead of on message text.
"""

from __future__ import annotations


class AgentOpsError(RuntimeError):
    """Base class for engine errors."""

    code = "agentops_error"

    def __init__(self, message: str, **detail: object) -> None:
        super().__init__(message)
        self.detail = dict(detail)


class GraphError(AgentOpsError):
    """The state graph is malformed or a router returned an unknown key."""

    code = "graph_error"


class ToolError(AgentOpsError):
    """Base class for tool related failures."""

    code = "tool_error"


class ToolValidationError(ToolError):
    """Arguments do not match the declared schema."""

    code = "bad_args"

    def __init__(self, message: str, problems: list[dict] | None = None) -> None:
        super().__init__(message, problems=problems or [])
        self.problems = problems or []


class ToolPermissionError(ToolError):
    """The calling agent was not granted the tool's permission class."""

    code = "permission_denied"


class ToolNotFoundError(ToolError):
    """No tool with that name is registered."""

    code = "unknown_tool"
