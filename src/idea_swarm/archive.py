"""MAP-Elites / Quality-Diversity niche archive preserving diverse deepened ideas."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

from .canonical import content_sha256
from .grid_runtime import NodeGridRuntime


@dataclass
class IdeaNode:
    """Universal domain-agnostic idea/hypothesis/architecture node inside the mutation DAG."""

    node_id: str
    title: str
    thesis: str
    depth_rung: int = 0
    parent_ids: List[str] = field(default_factory=list)
    operator_id: str = "seed"
    controls: List[str] = field(default_factory=list)
    components: List[str] = field(default_factory=list)
    verification_gates: List[str] = field(default_factory=list)
    micro_model_plan: Dict[str, str] = field(default_factory=dict)
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    scenario_outcomes: List[Dict[str, Any]] = field(default_factory=list)
    scores: Dict[str, int] = field(default_factory=dict)
    composite_score: int = 0
    tags: List[str] = field(default_factory=list)
    receipt_hash: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MapElitesArchive:
    """
    Quality-Diversity niche archive indexed by (depth_rung, novelty_bin, resilience_bin).
    Keeps the highest-scoring champion in every distinct behavioral niche so idea mutation
    never collapses into homogeneous variations.
    """

    def __init__(self, grid: NodeGridRuntime) -> None:
        self.grid = grid
        self.cells: Dict[Tuple[int, int, int], IdeaNode] = {}
        self.all_nodes: Dict[str, IdeaNode] = {}
        self.edges: List[Dict[str, str]] = []

    def _bin_index(self, score: int, bin_count: int) -> int:
        scale_max = int(self.grid.get("confidence_scale_max"))
        clamped = max(0, min(scale_max, int(score)))
        if clamped >= scale_max:
            return max(0, bin_count - 1)
        return (clamped * bin_count) // max(1, scale_max)

    def niche_key(self, node: IdeaNode) -> Tuple[int, int, int]:
        max_depth = int(self.grid.get("max_depth_rung"))
        depth_idx = max(0, min(max_depth, int(node.depth_rung)))
        nov_bin = self._bin_index(int(node.scores.get("novelty", 0)), int(self.grid.get("novelty_bins")))
        rel_bin = self._bin_index(int(node.scores.get("reliability", 0)), int(self.grid.get("resilience_bins")))
        return (depth_idx, nov_bin, rel_bin)

    def insert(self, node: IdeaNode) -> bool:
        """
        Insert node into full lineage registry and update MAP-Elites niche if it improves
        or populates its (depth, novelty, resilience) cell. Returns True if promoted to elite.
        """
        prefix_len = int(self.grid.get("receipt_hash_prefix_len"))
        if not node.receipt_hash:
            node.receipt_hash = content_sha256(
                {
                    "node_id": node.node_id,
                    "title": node.title,
                    "depth_rung": node.depth_rung,
                    "operator_id": node.operator_id,
                    "scores": node.scores,
                    "composite_score": node.composite_score,
                },
                prefix_len,
            )
        self.all_nodes[node.node_id] = node
        for pid in node.parent_ids:
            self.edges.append({"from": pid, "to": node.node_id, "kind": "transforms_to", "operator": node.operator_id})
        key = self.niche_key(node)
        incumbent = self.cells.get(key)
        if incumbent is None or node.composite_score > incumbent.composite_score:
            self.cells[key] = node
            return True
        return False

    def elites(self) -> List[IdeaNode]:
        return sorted(self.cells.values(), key=lambda n: (-n.composite_score, -n.depth_rung, n.node_id))

    def pareto_frontier(self) -> List[IdeaNode]:
        """Extract non-dominated nodes across (reliability, novelty, applicability)."""
        candidates = list(self.cells.values())
        frontier: List[IdeaNode] = []
        for cand in candidates:
            c_rel = int(cand.scores.get("reliability", 0))
            c_nov = int(cand.scores.get("novelty", 0))
            c_app = int(cand.scores.get("applicability", 0))
            dominated = False
            for other in candidates:
                if other.node_id == cand.node_id:
                    continue
                o_rel = int(other.scores.get("reliability", 0))
                o_nov = int(other.scores.get("novelty", 0))
                o_app = int(other.scores.get("applicability", 0))
                if o_rel >= c_rel and o_nov >= c_nov and o_app >= c_app and (o_rel > c_rel or o_nov > c_nov or o_app > c_app):
                    dominated = True
                    break
            if not dominated:
                frontier.append(cand)
        return sorted(frontier, key=lambda n: (-n.composite_score, n.node_id))

    def select_parents(self, limit: int) -> List[IdeaNode]:
        """Select parent nodes according to grid selector_mode without losing diversity."""
        mode = str(self.grid.get("selector_mode"))
        if mode == "pareto_frontier":
            pool = self.pareto_frontier()
        elif mode == "depth_first_deepen":
            pool = sorted(self.cells.values(), key=lambda n: (-n.depth_rung, -n.composite_score, n.node_id))
        else:
            pool = self.elites()
        return pool[: max(1, limit)]

    def coverage_summary(self) -> Dict[str, Any]:
        total_niches = (int(self.grid.get("max_depth_rung")) + 1) * int(self.grid.get("novelty_bins")) * int(self.grid.get("resilience_bins"))
        max_depth_reached = max((n.depth_rung for n in self.cells.values()), default=0)
        return {
            "total_nodes_explored": len(self.all_nodes),
            "occupied_elites": len(self.cells),
            "total_niche_capacity": total_niches,
            "pareto_frontier_count": len(self.pareto_frontier()),
            "max_depth_reached": max_depth_reached,
            "lineage_edges": len(self.edges),
        }
