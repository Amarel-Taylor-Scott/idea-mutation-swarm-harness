"""Compiler exporting verified MAP-Elites champions into structured Org Brain / Intel JSONL feeds."""

from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from .archive import IdeaNode, MapElitesArchive
from .grid_runtime import NodeGridRuntime


class IntelBitEmitter:
    """Exports verified elite ideas as second-format Intel bits with typed attributes and graph connections."""

    def __init__(self, grid: NodeGridRuntime, source_link: str, by_tag: str = "idea-mutation-swarm") -> None:
        self.grid = grid
        self.source_link = source_link
        self.by_tag = by_tag

    def _clean(self, text: str, limit: int) -> str:
        out = str(text or "").replace("\u2014", " - ").replace("\u2013", "-")
        out = re.sub(r"\s+", " ", out).strip()
        return out[:limit]

    def _scaled_level(self, composite_score: int) -> int:
        lo = int(self.grid.get("intel_min_level"))
        hi = int(self.grid.get("intel_max_level"))
        scale_max = int(self.grid.get("confidence_scale_max"))
        clamped = max(0, min(scale_max, int(composite_score)))
        return lo + ((hi - lo) * clamped) // max(1, scale_max)

    def to_bit(self, node: IdeaNode, topic: str = "mutated-system-designs") -> Dict[str, Any]:
        today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        title_lim = int(self.grid.get("intel_title_max_chars"))
        text_lim = int(self.grid.get("intel_text_max_chars"))
        short_lim = int(self.grid.get("intel_short_max_chars"))

        parts = [
            node.thesis,
            f"Depth rung: L{node.depth_rung} via {node.operator_id}.",
            f"Controls ({len(node.controls)}): {', '.join(node.controls)}.",
            f"Verification gates ({len(node.verification_gates)}): {', '.join(node.verification_gates)}.",
            f"Scores: relevance={node.scores.get('relevance', 0)}, reliability={node.scores.get('reliability', 0)}, confidence={node.scores.get('confidence', 0)}, novelty={node.scores.get('novelty', 0)}, applicability={node.scores.get('applicability', 0)}, composite={node.composite_score}.",
        ]
        if node.micro_model_plan:
            parts.append(
                f"Micro-model plan: {node.micro_model_plan.get('micro_model', '')}; "
                f"Adapter merge: {node.micro_model_plan.get('adapter_weight_edit', '')}; "
                f"Router: {node.micro_model_plan.get('semantic_router', '')}."
            )
        full_text = self._clean(" ".join(parts), text_lim)
        conns = [
            {"to": pid, "kind": "built_on", "strength": int(self.grid.get("intel_max_level")), "why": f"Mutated via {node.operator_id}"}
            for pid in node.parent_ids
        ]
        return {
            "id": node.node_id,
            "title": self._clean(node.title, title_lim),
            "text": full_text,
            "short": self._clean(node.thesis, short_lim),
            "link": self.source_link,
            "kind": "architecture-mutation",
            "topic": topic,
            "level": self._scaled_level(node.composite_score),
            "at": today,
            "by": self.by_tag,
            "categories": ["ai-and-agents", "system-architectures", "persistent-swarms"],
            "labels": list(dict.fromkeys([t.lower().replace("_", "-") for t in node.tags]))[: int(self.grid.get("scenario_branch_factor")) + int(self.grid.get("mutation_rounds"))],
            "attributes": {
                "depth_rung": {"value": f"L{node.depth_rung}"},
                "operator_id": {"value": node.operator_id},
                "composite_score": {"value": str(node.composite_score)},
                "confidence": {"value": str(node.scores.get("confidence", 0))},
                "reliability": {"value": str(node.scores.get("reliability", 0))},
                "receipt_hash": {"value": node.receipt_hash},
            },
            "asked_as": [self._clean(f"architecture {node.title}", title_lim)],
            "connections": conns,
        }

    def export_jsonl(self, archive: MapElitesArchive, out_path: Path, topic: str = "mutated-system-designs") -> int:
        limit = int(self.grid.get("intel_export_limit"))
        elites = archive.elites()[:limit]
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for node in elites:
                f.write(json.dumps(self.to_bit(node, topic=topic), ensure_ascii=False) + "\n")
        return len(elites)
