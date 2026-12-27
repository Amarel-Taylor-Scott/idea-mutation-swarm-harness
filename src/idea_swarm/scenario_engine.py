"""Branching BFS scenario/situation simulator and 5-axis contextual anti-inflation evaluator."""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Tuple

from .archive import IdeaNode
from .canonical import deduplicate_evidence, normalize_token_set
from .grid_runtime import NodeGridRuntime


class ScenarioSimulator:
    """
    Expands multi-step branching situation trees (bounded BFS) over operational stress regimes
    and evaluates every mutated idea across five separate contextual dimensions:
      1. relevance     - match to seed problem space
      2. reliability   - resilience across simulated operational hazards & verification gates
      3. confidence    - evidence-grounded support (0..100) protected against duplicate echo inflation
      4. novelty       - lexical/architectural divergence from ancestors + operator novelty
      5. applicability - concrete readiness (typed components, micro-model plan, gates, depth)
    """

    def __init__(self, grid: NodeGridRuntime) -> None:
        self.grid = grid
        self._op_map = {op["id"]: op for op in grid.operators()}

    def run_bfs_scenarios(self, node: IdeaNode) -> List[Dict[str, Any]]:
        """Explore branching failure/situation trees up to grid-configured BFS depth and branch factor."""
        regimes = self.grid.scenario_regimes()
        branch_factor = int(self.grid.get("scenario_branch_factor"))
        max_bfs_depth = int(self.grid.get("scenario_bfs_depth"))
        node_controls = set(node.controls)

        queue: deque[Tuple[int, List[str], List[Dict[str, Any]]]] = deque()
        for reg in regimes[:branch_factor]:
            queue.append((1, [reg["id"]], [reg]))

        outcomes: List[Dict[str, Any]] = []
        while queue:
            depth, path_ids, path_regs = queue.popleft()
            required: set[str] = set()
            for r in path_regs:
                required.update(r.get("required_controls") or [])
            covered = required & node_controls
            missing = sorted(required - node_controls)
            passed = len(missing) == 0
            outcomes.append(
                {
                    "scenario_path": " -> ".join(path_ids),
                    "bfs_depth": depth,
                    "required_count": len(required),
                    "covered_count": len(covered),
                    "missing_controls": missing,
                    "passed": passed,
                }
            )
            if depth < max_bfs_depth and not passed:
                # Deepen compound failure branch by combining with one distinct regime
                for nxt in regimes[:branch_factor]:
                    if nxt["id"] not in path_ids:
                        queue.append((depth + 1, path_ids + [nxt["id"]], path_regs + [nxt]))
                        break
        return outcomes

    def evaluate(self, node: IdeaNode, reference_nodes: List[IdeaNode]) -> Dict[str, Any]:
        """Compute separated 5-axis scores and composite score using grid weights."""
        scale_max = int(self.grid.get("confidence_scale_max"))
        prefix_len = int(self.grid.get("receipt_hash_prefix_len"))
        anti_inflation = bool(self.grid.get("enable_anti_inflation_guard"))

        outcomes = self.run_bfs_scenarios(node)
        node.scenario_outcomes = outcomes

        # 1. Reliability: ratio of covered controls + passed scenarios + verification gates
        total_req = sum(int(o["required_count"]) for o in outcomes)
        total_cov = sum(int(o["covered_count"]) for o in outcomes)
        passed_cnt = sum(1 for o in outcomes if o["passed"])
        coverage_score = (total_cov * scale_max) // max(1, total_req)
        pass_bonus = passed_cnt * int(self.grid.get("stress_pass_bonus"))
        reliability = min(scale_max, coverage_score + min(pass_bonus, scale_max - coverage_score))

        # 2. Confidence: strictly bounded by unique deduplicated independent evidence records
        unique_ev, dup_ev = deduplicate_evidence(node.evidence, prefix_len, anti_inflation)
        base_conf = int(self.grid.get("evidence_base_confidence"))
        src_bonus = min(
            int(self.grid.get("max_independent_bonus_cap")),
            len(unique_ev) * int(self.grid.get("independent_source_bonus")),
        )
        gate_bonus = min(
            scale_max - base_conf - int(self.grid.get("max_independent_bonus_cap")),
            len(node.verification_gates),
        )
        confidence = max(0, min(scale_max, base_conf + src_bonus + max(0, gate_bonus)))

        # 3. Novelty: Jaccard distance vs closest ancestor/peer + operator novelty boost
        node_tokens = normalize_token_set(f"{node.title} {node.thesis} {' '.join(node.controls)} {' '.join(node.components)}")
        min_dist_scaled = scale_max
        for ref in reference_nodes:
            if ref.node_id == node.node_id:
                continue
            ref_tokens = normalize_token_set(f"{ref.title} {ref.thesis} {' '.join(ref.controls)} {' '.join(ref.components)}")
            union_sz = len(node_tokens | ref_tokens)
            inter_sz = len(node_tokens & ref_tokens)
            dist_scaled = ((union_sz - inter_sz) * scale_max) // max(1, union_sz)
            if dist_scaled < min_dist_scaled:
                min_dist_scaled = dist_scaled
        op_boost = int((self._op_map.get(node.operator_id) or {}).get("novelty_boost", 0))
        jaccard_w = int(self.grid.get("novelty_jaccard_weight"))
        novelty = min(scale_max, (min_dist_scaled * jaccard_w) // max(1, scale_max) + op_boost)

        # 4. Relevance: token alignment with root seed(s) so mutations stay anchored to real goals
        root_tokens: set[str] = set()
        for ref in reference_nodes:
            if ref.depth_rung == 0:
                root_tokens |= normalize_token_set(f"{ref.title} {ref.thesis}")
        if not root_tokens:
            relevance = scale_max
        else:
            shared = len(node_tokens & root_tokens)
            relevance = min(scale_max, base_conf + (shared * (scale_max - base_conf)) // max(1, len(root_tokens)))

        # 5. Applicability: concrete architectural depth, components, gates, and micro-model readiness
        depth_bonus = node.depth_rung * int(self.grid.get("depth_bonus_per_rung"))
        concrete_parts = len(node.components) + len(node.verification_gates) + len(node.micro_model_plan)
        applicability = min(scale_max, base_conf + depth_bonus + concrete_parts)

        scores = {
            "relevance": int(relevance),
            "reliability": int(reliability),
            "confidence": int(confidence),
            "novelty": int(novelty),
            "applicability": int(applicability),
        }
        weights = self.grid.scoring_weights()
        divisor = self.grid.scoring_divisor()
        weighted_sum = sum(scores[k] * int(weights.get(k, 0)) for k in scores)
        composite = max(0, min(scale_max, weighted_sum // max(1, divisor)))

        node.scores = scores
        node.composite_score = composite
        return {
            "scores": scores,
            "composite_score": composite,
            "unique_evidence_count": len(unique_ev),
            "duplicate_evidence_blocked": dup_ev,
            "scenarios_passed": passed_cnt,
            "scenarios_total": len(outcomes),
        }
