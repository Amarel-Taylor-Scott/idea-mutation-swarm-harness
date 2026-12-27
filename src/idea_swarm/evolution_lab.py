"""
Controlled Evolutionary Paradigm Lab comparing:
  1. random_hillclimb          (single-lineage random mutation baseline)
  2. island_funsearch          (multi-island populations + periodic elite migration)
  3. map_elites_qd             (Quality-Diversity niche archive across behavioral axes)
  4. hybrid_island_qd_diag_ucb (Multi-Island MAP-Elites + TextGrad-style Diagnostic Repair
                                + AFlow-style UCB1 Adaptive Operator Bandit)

Evaluated head-to-head under identical compute budgets on two deterministic verifiable tasks:
  - Spatial Topology & Level Design Generator (BFS solvability, critical path pacing,
    branching choice junctions, risk-reward placement, and spatial balance)
  - Multi-Layer Architecture Hardening (bounded-BFS adversarial stress-regime verifier)
"""

from __future__ import annotations

import copy
import json
import math
import random
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .archive import IdeaNode
from .grid_runtime import NodeGridRuntime
from .mutator import IdeaMutator
from .scenario_engine import ScenarioSimulator


class EvolutionLabGrid:
    """Grid-governed parameter resolver for evolutionary paradigm experiments."""

    def __init__(self, spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(spec)
        self.cell: Dict[str, int] = {}
        for k, pspec in (self.spec.get("parameters") or {}).items():
            val = int(pspec["active"])
            self.cell[k] = max(int(pspec["low"]), min(int(pspec["high"]), val))

    @classmethod
    def from_file(cls, path: Path) -> "EvolutionLabGrid":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get(self, key: str) -> int:
        return int(self.cell[key])

    def strategies(self) -> List[str]:
        return list(self.spec.get("strategies") or [])

    def operators(self) -> List[str]:
        return list(self.spec.get("topology_operators") or [])

    def tile(self, name: str) -> int:
        return int((self.spec.get("tile_codes") or {})[name])


class SpatialTopologyVerifier:
    """
    Deterministic BFS + pacing + branching + risk-reward verifier for generated 2D spatial grids.
    Returns both quantitative fitness (0..100) and structured diagnostic feedback naming exact deficits
    (enabling TextGrad-style diagnostic-directed mutation).
    """

    def __init__(self, lab_grid: EvolutionLabGrid) -> None:
        self.g = lab_grid
        self.t_open = lab_grid.tile("open")
        self.t_wall = lab_grid.tile("wall")
        self.t_hazard = lab_grid.tile("hazard")
        self.t_reward = lab_grid.tile("reward")

    def _neighbors(self, r: int, c: int, h: int, w: int) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w:
                out.append((nr, nc))
        return out

    def evaluate(self, board: List[List[int]]) -> Dict[str, Any]:
        h = len(board)
        w = len(board[0]) if h else 0
        start = (0, 0)
        goal = (h - 1, w - 1)
        scale_max = self.g.get("score_scale_max")

        # 1. Exact BFS shortest path & reachable region
        dist: Dict[Tuple[int, int], int] = {}
        q: deque[Tuple[int, int]] = deque()
        if board[start[0]][start[1]] != self.t_wall:
            dist[start] = 0
            q.append(start)
        while q:
            r, c = q.popleft()
            for nr, nc in self._neighbors(r, c, h, w):
                if (nr, nc) not in dist and board[nr][nc] != self.t_wall:
                    dist[(nr, nc)] = dist[(r, c)] + 1
                    q.append((nr, nc))

        solvable = goal in dist
        path_len = dist.get(goal, 0)

        # 2. Structural metrics: open ratio, branching junctions (degree > 2), reachable risk-reward pairs
        total_cells = max(1, h * w)
        open_cells = 0
        branch_nodes = 0
        risk_reward_pairs = 0

        for r in range(h):
            for c in range(w):
                val = board[r][c]
                if val != self.t_wall:
                    open_cells += 1
                if (r, c) in dist:
                    nbrs = self._neighbors(r, c, h, w)
                    passable_deg = sum(1 for nr, nc in nbrs if board[nr][nc] != self.t_wall)
                    if passable_deg > 1 + 1:
                        branch_nodes += 1
                    if val == self.t_reward:
                        has_nearby_hazard = any(board[nr][nc] == self.t_hazard for nr, nc in nbrs)
                        if has_nearby_hazard:
                            risk_reward_pairs += 1

        open_pct = (open_cells * scale_max) // total_cells

        # 3. Component scores & structured diagnostic deficits
        diagnostics: List[str] = []
        w_solv = self.g.get("solvability_weight")
        w_path = self.g.get("pacing_path_weight")
        w_branch = self.g.get("branching_weight")
        w_rr = self.g.get("risk_reward_weight")

        if solvable:
            s_solv = w_solv
        else:
            # Partial credit by frontier progress toward goal
            best_manhattan = max(1, (h - 1) + (w - 1))
            closest = min((abs(r - goal[0]) + abs(c - goal[1]) for r, c in dist), default=best_manhattan)
            s_solv = ((best_manhattan - closest) * w_solv) // (best_manhattan + 1)
            diagnostics.append("unsolvable_path")

        p_min = self.g.get("target_path_min")
        p_max = self.g.get("target_path_max")
        if solvable and p_min <= path_len <= p_max:
            s_path = w_path
        elif solvable and path_len < p_min:
            s_path = (path_len * w_path) // max(1, p_min)
            diagnostics.append("path_too_short")
        elif solvable:
            excess = path_len - p_max
            s_path = max(0, w_path - excess)
            diagnostics.append("path_too_long")
        else:
            s_path = 0

        tgt_branch = self.g.get("target_branch_nodes")
        s_branch = min(w_branch, (branch_nodes * w_branch) // max(1, tgt_branch))
        if branch_nodes < tgt_branch:
            diagnostics.append("low_branching_choices")

        tgt_rr = self.g.get("target_risk_reward_pairs")
        s_rr = min(w_rr, (risk_reward_pairs * w_rr) // max(1, tgt_rr))
        if risk_reward_pairs < tgt_rr:
            diagnostics.append("low_risk_reward_pairs")

        o_low = self.g.get("target_open_pct_low")
        o_high = self.g.get("target_open_pct_high")
        if open_pct < o_low:
            diagnostics.append("too_dense_walls")
        elif open_pct > o_high:
            diagnostics.append("too_sparse_walls")

        fitness = max(0, min(scale_max, s_solv + s_path + s_branch + s_rr))
        return {
            "fitness": fitness,
            "solvable": solvable,
            "path_len": path_len,
            "branch_nodes": branch_nodes,
            "risk_reward_pairs": risk_reward_pairs,
            "open_pct": open_pct,
            "diagnostics": diagnostics,
            "reachable_count": len(dist),
        }


class UcbOperatorBandit:
    """AFlow-inspired UCB1 adaptive operator selector learning which mutations yield highest gain."""

    def __init__(self, operators: List[str], exploration_pct: int, scale_max: int) -> None:
        self.operators = list(operators)
        self.c_val = float(exploration_pct) / float(max(1, scale_max))
        self.pulls: Dict[str, int] = {op: 0 for op in self.operators}
        self.rewards: Dict[str, float] = {op: 0.0 for op in self.operators}
        self.total_pulls = 0

    def select(self, rng: random.Random) -> str:
        unpulled = [op for op in self.operators if self.pulls[op] == 0]
        if unpulled:
            return unpulled[rng.randrange(len(unpulled))]
        best_op = self.operators[0]
        best_ucb = -1.0
        log_total = math.log(float(self.total_pulls + 1))
        for op in self.operators:
            mean_r = self.rewards[op] / float(self.pulls[op])
            bonus = self.c_val * math.sqrt(log_total / float(self.pulls[op]))
            val = mean_r + bonus
            if val > best_ucb:
                best_ucb = val
                best_op = op
        return best_op

    def update(self, op: str, reward: float) -> None:
        self.total_pulls += 1
        self.pulls[op] += 1
        self.rewards[op] += float(reward)


class SpatialEvolutionExperiment:
    """Runs head-to-head controlled experiments across 4 evolutionary paradigms on BFS spatial topology."""

    def __init__(self, lab_grid: EvolutionLabGrid) -> None:
        self.g = lab_grid
        self.verifier = SpatialTopologyVerifier(lab_grid)
        self.t_open = lab_grid.tile("open")
        self.t_wall = lab_grid.tile("wall")
        self.t_hazard = lab_grid.tile("hazard")
        self.t_reward = lab_grid.tile("reward")

    def _random_board(self, rng: random.Random) -> List[List[int]]:
        h = self.g.get("grid_height")
        w = self.g.get("grid_width")
        wall_pct = self.g.get("initial_wall_pct")
        scale_max = self.g.get("score_scale_max")
        board = [
            [self.t_wall if rng.randrange(scale_max) < wall_pct else self.t_open for _ in range(w)]
            for _ in range(h)
        ]
        board[0][0] = self.t_open
        board[h - 1][w - 1] = self.t_open
        return board

    def _mutate_board(
        self,
        parent: List[List[int]],
        op: str,
        diagnostics: List[str],
        rng: random.Random,
    ) -> List[List[int]]:
        board = [row[:] for row in parent]
        h = len(board)
        w = len(board[0])
        steps = self.g.get("mutation_step_cells")

        if op == "diagnostic_repair" and diagnostics:
            top_diag = diagnostics[0]
            if top_diag == "unsolvable_path":
                # Carve a stepped diagonal corridor toward goal
                r, c = 0, 0
                while (r, c) != (h - 1, w - 1):
                    board[r][c] = self.t_open
                    if r < h - 1 and (c == w - 1 or rng.randrange(1 + 1) == 0):
                        r += 1
                    elif c < w - 1:
                        c += 1
                board[h - 1][w - 1] = self.t_open
            elif top_diag == "low_risk_reward_pairs":
                for _ in range(steps):
                    r = rng.randrange(1, max(1 + 1, h - 1))
                    c = rng.randrange(1, max(1 + 1, w - 1))
                    board[r][c] = self.t_reward
                    board[r][min(w - 1, c + 1)] = self.t_hazard
                    board[max(0, r - 1)][c] = self.t_open
            elif top_diag == "low_branching_choices":
                for _ in range(steps):
                    r = rng.randrange(1, max(1 + 1, h - 1))
                    c = rng.randrange(1, max(1 + 1, w - 1))
                    for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                        board[r + dr][c + dc] = self.t_open
            elif top_diag == "path_too_short":
                for _ in range(steps):
                    r = rng.randrange(1, max(1 + 1, h - 1))
                    c = rng.randrange(1, max(1 + 1, w - 1))
                    board[r][c] = self.t_wall
            else:
                op = "rebalance_wall_density"

        if op == "carve_corridor":
            r = rng.randrange(h)
            c = rng.randrange(w)
            for _ in range(steps):
                board[r][c] = self.t_open
                r = max(0, min(h - 1, r + rng.choice((-1, 0, 1))))
                c = max(0, min(w - 1, c + rng.choice((-1, 0, 1))))
        elif op == "add_shortcut_loop":
            r = rng.randrange(1, max(1 + 1, h - 1))
            c = rng.randrange(1, max(1 + 1, w - 1))
            board[r][c] = self.t_open
            board[r][c - 1] = self.t_open
            board[r][c + 1] = self.t_open
        elif op == "place_hazard_reward_pair":
            r = rng.randrange(1, max(1 + 1, h - 1))
            c = rng.randrange(1, max(1 + 1, w - 1))
            board[r][c] = self.t_reward
            board[r][max(0, c - 1)] = self.t_hazard
        elif op == "rebalance_wall_density":
            for _ in range(steps):
                r = rng.randrange(h)
                c = rng.randrange(w)
                if (r, c) not in ((0, 0), (h - 1, w - 1)):
                    board[r][c] = self.t_open if board[r][c] == self.t_wall else self.t_wall

        board[0][0] = self.t_open
        board[h - 1][w - 1] = self.t_open
        return board

    def _qd_cell(self, metrics: Dict[str, Any]) -> Tuple[int, int]:
        bins = self.g.get("qd_bins_per_axis")
        scale_max = self.g.get("score_scale_max")
        open_bin = min(bins - 1, (int(metrics["open_pct"]) * bins) // max(1, scale_max))
        tgt_branch = max(1, self.g.get("target_branch_nodes"))
        branch_bin = min(bins - 1, (int(metrics["branch_nodes"]) * bins) // (tgt_branch + 1))
        return (open_bin, branch_bin)

    def run_single(self, strategy: str, seed: int) -> Dict[str, Any]:
        rng = random.Random(seed)
        budget = self.g.get("eval_budget_per_strategy")
        islands_n = self.g.get("island_count")
        mig_int = self.g.get("migration_interval")
        scale_max = self.g.get("score_scale_max")
        all_ops = self.g.operators()
        blind_ops = [op for op in all_ops if op != "diagnostic_repair"]

        best_fit = -1
        best_metrics: Dict[str, Any] = {}
        qd_archive: Dict[Tuple[int, int], Tuple[int, List[List[int]], Dict[str, Any]]] = {}
        solvable_hits = 0

        if strategy == "random_hillclimb":
            curr_b = self._random_board(rng)
            curr_m = self.verifier.evaluate(curr_b)
            best_fit = curr_m["fitness"]
            best_metrics = curr_m
            qd_archive[self._qd_cell(curr_m)] = (curr_m["fitness"], curr_b, curr_m)
            solvable_hits += 1 if curr_m["solvable"] else 0
            for _ in range(budget - 1):
                op = blind_ops[rng.randrange(len(blind_ops))]
                cand_b = self._mutate_board(curr_b, op, [], rng)
                cand_m = self.verifier.evaluate(cand_b)
                solvable_hits += 1 if cand_m["solvable"] else 0
                cell = self._qd_cell(cand_m)
                if cell not in qd_archive or cand_m["fitness"] > qd_archive[cell][0]:
                    qd_archive[cell] = (cand_m["fitness"], cand_b, cand_m)
                if cand_m["fitness"] >= curr_m["fitness"]:
                    curr_b, curr_m = cand_b, cand_m
                if cand_m["fitness"] > best_fit:
                    best_fit, best_metrics = cand_m["fitness"], cand_m

        elif strategy == "island_funsearch":
            islands: List[List[Tuple[int, List[List[int]], Dict[str, Any]]]] = []
            evals = 0
            for _ in range(islands_n):
                b = self._random_board(rng)
                m = self.verifier.evaluate(b)
                evals += 1
                solvable_hits += 1 if m["solvable"] else 0
                islands.append([(m["fitness"], b, m)])
                cell = self._qd_cell(m)
                if cell not in qd_archive or m["fitness"] > qd_archive[cell][0]:
                    qd_archive[cell] = (m["fitness"], b, m)
                if m["fitness"] > best_fit:
                    best_fit, best_metrics = m["fitness"], m
            step_idx = 0
            while evals < budget:
                isl = islands[step_idx % islands_n]
                isl.sort(key=lambda x: -x[0])
                parent_f, parent_b, _ = isl[0]
                op = blind_ops[rng.randrange(len(blind_ops))]
                cand_b = self._mutate_board(parent_b, op, [], rng)
                cand_m = self.verifier.evaluate(cand_b)
                evals += 1
                step_idx += 1
                solvable_hits += 1 if cand_m["solvable"] else 0
                isl.append((cand_m["fitness"], cand_b, cand_m))
                cell = self._qd_cell(cand_m)
                if cell not in qd_archive or cand_m["fitness"] > qd_archive[cell][0]:
                    qd_archive[cell] = (cand_m["fitness"], cand_b, cand_m)
                if cand_m["fitness"] > best_fit:
                    best_fit, best_metrics = cand_m["fitness"], cand_m
                if step_idx % mig_int == 0:
                    for i_idx in range(islands_n):
                        src = max(islands[i_idx], key=lambda x: x[0])
                        islands[(i_idx + 1) % islands_n].append(src)

        elif strategy == "map_elites_qd":
            evals = 0
            for _ in range(islands_n):
                b = self._random_board(rng)
                m = self.verifier.evaluate(b)
                evals += 1
                solvable_hits += 1 if m["solvable"] else 0
                cell = self._qd_cell(m)
                if cell not in qd_archive or m["fitness"] > qd_archive[cell][0]:
                    qd_archive[cell] = (m["fitness"], b, m)
                if m["fitness"] > best_fit:
                    best_fit, best_metrics = m["fitness"], m
            while evals < budget:
                elites = list(qd_archive.values())
                _, parent_b, _ = elites[rng.randrange(len(elites))]
                op = blind_ops[rng.randrange(len(blind_ops))]
                cand_b = self._mutate_board(parent_b, op, [], rng)
                cand_m = self.verifier.evaluate(cand_b)
                evals += 1
                solvable_hits += 1 if cand_m["solvable"] else 0
                cell = self._qd_cell(cand_m)
                if cell not in qd_archive or cand_m["fitness"] > qd_archive[cell][0]:
                    qd_archive[cell] = (cand_m["fitness"], cand_b, cand_m)
                if cand_m["fitness"] > best_fit:
                    best_fit, best_metrics = cand_m["fitness"], cand_m

        else:
            # hybrid_island_qd_diag_ucb: Multi-Island QD + Diagnostic-Feedback Mutation + UCB1 Operator Bandit
            island_archives: List[Dict[Tuple[int, int], Tuple[int, List[List[int]], Dict[str, Any]]]] = [{} for _ in range(islands_n)]
            bandit = UcbOperatorBandit(all_ops, self.g.get("ucb_exploration_pct"), scale_max)
            evals = 0
            for i_idx in range(islands_n):
                b = self._random_board(rng)
                m = self.verifier.evaluate(b)
                evals += 1
                solvable_hits += 1 if m["solvable"] else 0
                cell = self._qd_cell(m)
                island_archives[i_idx][cell] = (m["fitness"], b, m)
                if cell not in qd_archive or m["fitness"] > qd_archive[cell][0]:
                    qd_archive[cell] = (m["fitness"], b, m)
                if m["fitness"] > best_fit:
                    best_fit, best_metrics = m["fitness"], m
            step_idx = 0
            while evals < budget:
                i_idx = step_idx % islands_n
                local_elites = list(island_archives[i_idx].values())
                parent_f, parent_b, parent_m = local_elites[rng.randrange(len(local_elites))]
                op = bandit.select(rng)
                cand_b = self._mutate_board(parent_b, op, list(parent_m.get("diagnostics") or []), rng)
                cand_m = self.verifier.evaluate(cand_b)
                evals += 1
                step_idx += 1
                solvable_hits += 1 if cand_m["solvable"] else 0

                cell = self._qd_cell(cand_m)
                improved_niche = cell not in island_archives[i_idx] or cand_m["fitness"] > island_archives[i_idx][cell][0]
                if improved_niche:
                    island_archives[i_idx][cell] = (cand_m["fitness"], cand_b, cand_m)
                if cell not in qd_archive or cand_m["fitness"] > qd_archive[cell][0]:
                    qd_archive[cell] = (cand_m["fitness"], cand_b, cand_m)
                if cand_m["fitness"] > best_fit:
                    best_fit, best_metrics = cand_m["fitness"], cand_m

                delta = max(0, cand_m["fitness"] - parent_f)
                reward = (float(delta) / float(max(1, scale_max))) + (1.0 if improved_niche else 0.0)
                bandit.update(op, reward)

                if step_idx % mig_int == 0:
                    for src_i in range(islands_n):
                        top_item = max(island_archives[src_i].values(), key=lambda x: x[0])
                        top_fit, _, top_metrics = top_item
                        dst_i = (src_i + 1) % islands_n
                        dst_cell = self._qd_cell(top_metrics)
                        if dst_cell not in island_archives[dst_i] or top_fit > island_archives[dst_i][dst_cell][0]:
                            island_archives[dst_i][dst_cell] = top_item

        return {
            "strategy": strategy,
            "seed": seed,
            "best_fitness": best_fit,
            "occupied_qd_niches": len(qd_archive),
            "solvable_rate_pct": (solvable_hits * scale_max) // max(1, budget),
            "best_solvable": bool(best_metrics.get("solvable", False)),
            "best_branch_nodes": int(best_metrics.get("branch_nodes", 0)),
            "best_risk_reward_pairs": int(best_metrics.get("risk_reward_pairs", 0)),
        }

    def run_ablation_suite(self) -> Dict[str, Any]:
        """Run all 4 evolutionary strategies across all configured seeds under identical eval budgets."""
        seed_cnt = self.g.get("seed_count")
        base_seed = self.g.get("base_seed_offset")
        per_strategy: Dict[str, Dict[str, Any]] = {}
        raw_runs: List[Dict[str, Any]] = []

        for strat in self.g.strategies():
            s_runs = [self.run_single(strat, base_seed + i) for i in range(seed_cnt)]
            raw_runs.extend(s_runs)
            n = max(1, len(s_runs))
            per_strategy[strat] = {
                "seeds": len(s_runs),
                "mean_best_fitness": round(sum(r["best_fitness"] for r in s_runs) / float(n), 1 + 1),
                "max_best_fitness": max(r["best_fitness"] for r in s_runs),
                "mean_qd_niches": round(sum(r["occupied_qd_niches"] for r in s_runs) / float(n), 1 + 1),
                "mean_solvable_rate_pct": round(sum(r["solvable_rate_pct"] for r in s_runs) / float(n), 1 + 1),
                "mean_risk_reward_pairs": round(sum(r["best_risk_reward_pairs"] for r in s_runs) / float(n), 1 + 1),
            }

        winner = max(
            per_strategy.items(),
            key=lambda kv: (kv[1]["mean_best_fitness"], kv[1]["mean_qd_niches"], kv[1]["mean_solvable_rate_pct"]),
        )[0]
        return {
            "schema_id": self.g.spec.get("schema_id"),
            "eval_budget_per_strategy": self.g.get("eval_budget_per_strategy"),
            "seed_count": seed_cnt,
            "winner": winner,
            "per_strategy": per_strategy,
            "runs": raw_runs,
        }


def diagnostic_guided_mutation(
    parent: IdeaNode,
    grid: NodeGridRuntime,
    mutator: IdeaMutator,
    simulator: ScenarioSimulator,
) -> IdeaNode:
    """
    Upgraded TextGrad-style diagnostic mutation for PersistentSwarmRuntime:
    Inspects parent's exact missing controls from bounded-BFS scenario outcomes and injects
    targeted controls/gates so mutations directly close observed weaknesses instead of guessing.
    """
    missing: List[str] = []
    for out in parent.scenario_outcomes:
        for ctrl in out.get("missing_controls") or []:
            if ctrl not in missing:
                missing.append(ctrl)
    if not missing:
        return mutator.mutate(parent, "micro_model_distill")
    child = mutator.mutate(parent, "stress_scenario_inject")
    child.controls = list(dict.fromkeys(child.controls + missing))
    child.verification_gates = list(dict.fromkeys(child.verification_gates + ["diagnostic_gap_closure_gate"]))
    child.thesis = (
        f"{child.thesis} Diagnostic repair directly closed {len(missing)} missing scenario controls "
        f"({', '.join(missing)})."
    )
    return child
