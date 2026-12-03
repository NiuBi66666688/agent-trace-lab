"""OpenAI-compatible provider (interface only; not used by the offline demo).

Wiring a real model is intentionally a one-file change:

    export AGENTOPS_LLM_BASE=https://api.openai.com/v1
    export AGENTOPS_LLM_KEY=sk-...
    export AGENTOPS_LLM_MODEL=gpt-4o-mini
    python -m agentops.demo --skin medical --provider openai

Design contract kept from the fake provider: the model may only return the JSON
decision object. Anything else is a provider error and the engine degrades to a
refusal instead of executing half-parsed text.

This module performs no network I/O at import time and raises a clear error when
the environment is not configured, so the offline test suite never touches it.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict

from .base import Decision, DecisionContext

SYSTEM_PROMPT = """You are the {role} of a retrieval-augmented assistant.
Answer with ONE json object and nothing else. Allowed shapes:
{"action":"call_tool","tool":"<name>","args":{...},"reason":"<short>"}
{"action":"answer","text":"<text>","reason":"<short>"}
{"action":"refuse","reason":"<code>"}
{"action":"pass"|"refine"|"refuse","reason":"<short>"}
Rules:
- only use tools from the provided tool list;
- never invent citations; cite only ids present in evidence;
- if evidence is insufficient, refuse with reason insufficient_evidence.
"""


class OpenAICompatProvider:
    name = "openai-compat"

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None) -> None:
        self.base_url = (base_url or os.environ.get("AGENTOPS_LLM_BASE") or "").rstrip("/")
        self.api_key = api_key or os.environ.get("AGENTOPS_LLM_KEY") or ""
        self.model = model or os.environ.get("AGENTOPS_LLM_MODEL") or "gpt-4o-mini"
        if not self.base_url or not self.api_key:
            raise RuntimeError(
                "openai provider not configured: set AGENTOPS_LLM_BASE and AGENTOPS_LLM_KEY"
            )
        self.calls = 0

    # -- prompt ----------------------------------------------------------
    def _payload(self, ctx: DecisionContext) -> Dict[str, Any]:
        tool_cards = [
            {
                "name": t["name"],
                "description": t["description"],
                "params": t.get("params", {}),
                "permission": t.get("permission"),
            }
            for t in ctx.skin.get("tools", [])
        ]
        evidence = [
            {"id": d.get("id"), "text": d.get("text"), "score": d.get("score")} for d in ctx.evidence[:4]
        ]
        user = {
            "question": ctx.query,
            "evidence": evidence,
            "tool_results": ctx.observations,
            "tools": tool_cards,
            "searches_used": ctx.searches,
        }
        return {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT.format(role=ctx.role)},
                {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
            ],
            "response_format": {"type": "json_object"},
        }

    # -- transport -------------------------------------------------------
    def decide(self, ctx: DecisionContext) -> Decision:
        payload = self._payload(ctx)
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + self.api_key,
            },
            method="POST",
        )
        self.calls += 1
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError("provider call failed: " + type(exc).__name__ + ": " + str(exc)) from exc
        content = body["choices"][0]["message"]["content"]
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RuntimeError("provider returned non-JSON content") from exc
        action = str(data.get("action", "refuse"))
        return Decision(
            action=action,
            tool=data.get("tool"),
            args=data.get("args") or {},
            text=str(data.get("text", "")),
            reason=str(data.get("reason", "")),
            note={"provider_model": self.model},
        )
