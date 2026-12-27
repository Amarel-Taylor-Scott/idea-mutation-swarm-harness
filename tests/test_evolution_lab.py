"""Tests verifying evolutionary paradigm ablation, diagnostic repair, and UCB1 bandit adaptation."""

from __future__ import annotations

from pathlib import Path

from idea_swarm.archive import IdeaNode
from idea_swarm.cli import main as cli_main
from idea_swarm.evolution_lab import (
    EvolutionLabGrid,
    SpatialEvolutionExperiment,
    diagnostic_guided_mutation,
)
from idea_swarm.grid_runtime import NodeGridRuntime
from idea_swarm.mutator import IdeaMutator
from idea_swarm.scenario_engine import ScenarioSimulator

REPO_ROOT = Path(__file__).resolve().parents[1]
LAB_GRID_FILE = REPO_ROOT / "config" / "evolution_lab_grid.json"
SWARM_GRID_FILE = REPO_ROOT / "config" / "mutation_swarm_grid.json"


def test_hybrid_island_qd_diag_ucb_outperforms_baseline_and_blind_qd() -> None:
    """Empirical regression test: diagnostic + UCB1 + island MAP-Elites beats blind hillclimb and blind QD."""
    lab_grid = EvolutionLabGrid.from_file(LAB_GRID_FILE)
    exp = SpatialEvolutionExperiment(lab_grid)
    res = exp.run_ablation_suite()

    ps = res["per_strategy"]
    assert res["winner"] == "hybrid_island_qd_diag_ucb"
    assert ps["hybrid_island_qd_diag_ucb"]["mean_best_fitness"] > ps["random_hillclimb"]["mean_best_fitness"]
    assert ps["hybrid_island_qd_diag_ucb"]["mean_solvable_rate_pct"] > ps["map_elites_qd"]["mean_solvable_rate_pct"]


def test_diagnostic_guided_mutation_closes_missing_stress_controls() -> None:
    """TextGrad-style diagnostic mutation reads exact failing BFS controls and closes every deficit."""
    grid = NodeGridRuntime.from_file(SWARM_GRID_FILE)
    mutator = IdeaMutator(grid)
    sim = ScenarioSimulator(grid)

    weak = IdeaNode(node_id="weak-seed", title="Minimal Draft", thesis="Unprotected draft node.")
    sim.evaluate(weak, [])
    weak_passed = sum(1 for o in weak.scenario_outcomes if o["passed"])

    repaired = diagnostic_guided_mutation(weak, grid, mutator, sim)
    sim.evaluate(repaired, [weak])
    repaired_passed = sum(1 for o in repaired.scenario_outcomes if o["passed"])

    assert repaired_passed > weak_passed
    assert repaired.scores["reliability"] > weak.scores["reliability"]
    assert "diagnostic_gap_closure_gate" in repaired.verification_gates


def test_cli_ablate_command(tmp_path: Path) -> None:
    out_file = tmp_path / "ablation.json"
    rc = cli_main(["ablate", "--lab-grid", str(LAB_GRID_FILE), "--out", str(out_file)])
    assert rc == 0
    assert out_file.is_file()
