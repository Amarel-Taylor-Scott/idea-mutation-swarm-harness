"""Queryable index of agent search protocols, meta-harness blueprints, and verification checklists."""

from __future__ import annotations

import copy
import datetime
import json
from pathlib import Path
from typing import Any, Dict, List

from .canonical import normalize_token_set


class ProtocolIndex:
    """Grid-governed queryable registry of search routines, meta-harnesses, and verification checklists."""

    def __init__(self, spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(spec)
        self.params: Dict[str, int] = {}
        for k, pspec in (self.spec.get("parameters") or {}).items():
            val = int(pspec["active"])
            self.params[k] = max(int(pspec["low"]), min(int(pspec["high"]), val))

    @classmethod
    def from_file(cls, path: Path) -> "ProtocolIndex":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get_param(self, key: str) -> int:
        return int(self.params[key])

    def list_protocols(self) -> List[Dict[str, Any]]:
        return list(self.spec.get("search_protocols") or [])

    def list_meta_harnesses(self) -> List[Dict[str, Any]]:
        return list(self.spec.get("meta_harnesses") or [])

    def list_checklists(self) -> List[Dict[str, Any]]:
        return list(self.spec.get("verification_checklists") or [])

    def search(self, query: str) -> List[Dict[str, Any]]:
        """Rank protocols, meta-harnesses, and checklists deterministically by token overlap."""
        q_tokens = normalize_token_set(query)
        pool: List[Dict[str, Any]] = []
        for kind, items in (
            ("search_protocol", self.list_protocols()),
            ("meta_harness", self.list_meta_harnesses()),
            ("verification_checklist", self.list_checklists()),
        ):
            for it in items:
                blob = json.dumps(it, ensure_ascii=False)
                overlap = len(q_tokens & normalize_token_set(blob))
                if not q_tokens or overlap > 0:
                    entry = dict(it)
                    entry["entry_kind"] = kind
                    entry["match_score"] = overlap
                    pool.append(entry)
        pool.sort(key=lambda x: (-int(x["match_score"]), str(x.get("id", ""))))
        return pool[: self.get_param("max_protocol_results")]

    def export_intel_bits(self, source_link: str, out_path: Path, by_tag: str = "meta-protocols-index") -> int:
        """Export every search protocol, meta-harness, and verification checklist as structured Intel JSONL."""
        today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rows: List[Dict[str, Any]] = []

        for p in self.list_protocols():
            steps_txt = " ".join(f"({i + 1}) {s}" for i, s in enumerate(p.get("steps") or []))
            rows.append({
                "id": p["id"],
                "title": p["title"],
                "text": f"When to use: {p.get('when_to_use', '')} Steps: {steps_txt}",
                "link": source_link,
                "kind": "protocol",
                "topic": "agent-search-protocols",
                "level": self.get_param("min_confidence_usable") + len(p.get("steps") or []),
                "at": today,
                "by": by_tag,
                "labels": list(p.get("tags") or []),
            })

        for h in self.list_meta_harnesses():
            rows.append({
                "id": h["id"],
                "title": h["title"],
                "text": f"Problem: {h.get('problem', '')} Meta-Harness Solution: {h.get('solution', '')}",
                "link": source_link,
                "kind": "meta-harness",
                "topic": "meta-harness-patterns",
                "level": self.get_param("min_confidence_usable") + len(h.get("tags") or []),
                "at": today,
                "by": by_tag,
                "labels": list(h.get("tags") or []),
            })

        for c in self.list_checklists():
            checks_txt = " ".join(f"[{i + 1}] {s}" for i, s in enumerate(c.get("checks") or []))
            rows.append({
                "id": c["id"],
                "title": c["title"],
                "text": f"Mandatory Verification Checks: {checks_txt}",
                "link": source_link,
                "kind": "checklist",
                "topic": "agent-verification-checklists",
                "level": self.get_param("min_confidence_usable") + len(c.get("checks") or []),
                "at": today,
                "by": by_tag,
                "labels": list(c.get("tags") or []),
            })

        with open(out_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return len(rows)
