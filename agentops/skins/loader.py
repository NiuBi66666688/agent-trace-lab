"""Skin loader.

A skin is *only* configuration: tool table, permissions, retrieval corpus, guard
thresholds, answer templates. The engine has no branch on skin name, which is the
property that makes "one engine, three products" credible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
CORPUS_DIR = Path(__file__).resolve().parent / "corpus"


@dataclass
class Skin:
    name: str
    data: Dict[str, Any]
    config_path: Path
    _corpora: Dict[str, List[dict]] = field(default_factory=dict, repr=False)

    # -- shortcuts -------------------------------------------------------
    @property
    def display_name(self) -> str:
        return str(self.data.get("display_name", self.name))

    @property
    def description(self) -> str:
        return str(self.data.get("description", ""))

    @property
    def permissions(self) -> List[str]:
        return list(self.data.get("permissions", ["read"]))

    @property
    def data_dir(self) -> Path:
        return CORPUS_DIR

    @property
    def guards(self) -> Dict[str, Any]:
        return self.data.get("guards", {})

    @property
    def composer(self) -> Dict[str, Any]:
        return self.data.get("composer", {})

    @property
    def aspects(self) -> List[dict]:
        return list(self.data.get("aspects", []))

    def policy(self, key: str, default: Any = None) -> Any:
        return (self.data.get("policy") or {}).get(key, default)

    def refusal(self, key: str, default: str = "") -> str:
        block = (self.data.get("refusals") or {}).get(key) or {}
        return str(block.get("message", default))

    def refusal_guidance(self, key: str, default: str = "") -> str:
        block = (self.data.get("refusals") or {}).get(key) or {}
        return str(block.get("guidance", default))

    # -- corpora ---------------------------------------------------------
    def corpora(self) -> Dict[str, List[dict]]:
        if self._corpora:
            return self._corpora
        names = {tool["corpus"] for tool in self.data.get("tools", []) if tool.get("corpus")}
        for name in sorted(names):
            path = CORPUS_DIR / (name + ".jsonl")
            rows: List[dict] = []
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
            self._corpora[name] = rows
        return self._corpora


def load_skin(name: str) -> Skin:
    path = CONFIG_DIR / (name + ".json")
    if not path.exists():
        available = ", ".join(list_skins())
        raise FileNotFoundError("unknown skin '" + name + "'; available: " + available)
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("name") != name:
        raise ValueError("skin config name mismatch: " + str(data.get("name")) + " != " + name)
    return Skin(name=name, data=data, config_path=path)


def list_skins() -> List[str]:
    return sorted(p.stem for p in CONFIG_DIR.glob("*.json"))
