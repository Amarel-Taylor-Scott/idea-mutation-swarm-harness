"""Tests for multi-domain evolutionary ablations, 20-worker WAL chaos stress test, and Cloud-PC kit."""

from __future__ import annotations

from pathlib import Path

from idea_swarm.cloud_pc_kit import CloudPcSwarmKit
from idea_swarm.grid_runtime import NodeGridRuntime
from idea_swarm.multi_domain_lab import (
    MultiDomainLabGrid,
    RouterCascadeBenchmark,
    WeightSpaceAdapterBenchmark,
    run_20_worker_chaos_swarm_benchmark,
)
import json

REPO_ROOT = Path(__file__).resolve().parents[1]
SWARM_GRID = REPO_ROOT / "config" / "mutation_swarm_grid.json"
MULTI_GRID = REPO_ROOT / "config" / "multi_domain_experiments_grid.json"
SEEDS_FILE = REPO_ROOT / "examples" / "seed_ideas.json"


def test_router_cascade_diagnostic_hybrid_beats_hillclimb() -> None:
    mgrid = MultiDomainLabGrid.from_file(MULTI_GRID)
    res = RouterCascadeBenchmark(mgrid).run_ablation()
    ps = res["per_strategy"]
    best_diag = max(
        ps["hybrid_island_qd_diag_ucb"]["mean_best_fitness"],
        ps["portfolio_qd_thompson_xover"]["mean_best_fitness"],
    )
    assert best_diag >= ps["random_hillclimb"]["mean_best_fitness"]
    assert best_diag >= ps["map_elites_qd"]["mean_best_fitness"]


def test_weight_space_adapter_soup_diagnostic_beats_blind() -> None:
    mgrid = MultiDomainLabGrid.from_file(MULTI_GRID)
    res = WeightSpaceAdapterBenchmark(mgrid).run_ablation()
    ps = res["per_strategy"]
    best_diag = max(
        ps["hybrid_island_qd_diag_ucb"]["mean_best_fitness"],
        ps["portfolio_qd_thompson_xover"]["mean_best_fitness"],
    )
    assert best_diag > ps["random_hillclimb"]["mean_best_fitness"]
    assert best_diag > ps["map_elites_qd"]["mean_best_fitness"]


def test_20_worker_wal_chaos_zero_lost_tasks_and_zero_lock_errors(tmp_path: Path) -> None:
    sgrid = NodeGridRuntime.from_file(SWARM_GRID)
    mgrid = MultiDomainLabGrid.from_file(MULTI_GRID)
    seeds = json.loads(SEEDS_FILE.read_text(encoding="utf-8"))
    report = run_20_worker_chaos_swarm_benchmark(tmp_path / "chaos20.sqlite", sgrid, mgrid, seeds)
    assert report["worker_count"] == 20
    assert report["tasks_lost"] == 0
    assert report["tasks_done"] == report["tasks_enqueued"]
    assert report["sqlite_lock_errors"] == 0
    assert report["crashes_injected"] > 0
    assert report["stale_leases_reclaimed"] == report["crashes_injected"]
    assert report["bilateral_messages_logged"] >= report["crashes_injected"]


def test_cloud_pc_kit_offline_ephemeral_cycle(tmp_path: Path) -> None:
    sgrid = NodeGridRuntime.from_file(SWARM_GRID)
    mgrid = MultiDomainLabGrid.from_file(MULTI_GRID)
    kit = CloudPcSwarmKit(sgrid, mgrid)
    receipt = kit.run_ephemeral_cloud_pc_cycle(tmp_path / "cloud_pc_ws", live_pull=False)
    assert receipt["exported_bits"] >= 6
    assert len(receipt["checkpoint_sha256"]) == int(sgrid.get("receipt_hash_prefix_len"))
    assert Path(receipt["elites_jsonl"]).is_file()
