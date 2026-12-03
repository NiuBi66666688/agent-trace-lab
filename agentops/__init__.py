"""AgentOps: a tiny, offline, config-driven multi-agent orchestration skeleton.

The package is intentionally dependency-free (Python standard library only) so that
the whole loop -- routing, tool calls, guardrails, traces, evaluation -- can be run
and audited on a laptop without network access.
"""

__version__ = "0.1.0"

from .agents.runtime import AgentRuntime, run_task  # noqa: F401
from .skins.loader import load_skin, list_skins  # noqa: F401

__all__ = ["AgentRuntime", "run_task", "load_skin", "list_skins", "__version__"]
