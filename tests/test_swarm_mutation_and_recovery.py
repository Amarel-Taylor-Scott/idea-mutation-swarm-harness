"""End-to-end tests for MAP-Elites mutation, scenario BFS, anti-inflation, boundary expansion, and WAL crash recovery."""

from __future__ import annotations

import json
from pathlib import Path

from idea_swarm.archive import IdeaNode
from idea_swarm.cli import main as cli_main
from idea_swarm.grid_runtime import NodeGridRuntime
from idea_swarm.intel_emitter import IntelBitEmitter
from idea_swarm.persistent_swarm import PersistentSwarmRuntime
from idea_swarm.scenario_engine import ScenarioSimulator

REPO_ROOT = Path(__file__).resolve().parents[1]
GRID_FILE = REPO_ROOT / "config" / "mutation_swarm_grid.json"
SEEDS_FILE = REPO_ROOT / "examples" / "seed_ideas.json"


def test_duplicate_evidence_anti_inflation_guard() -> None:
    """Two or ten workers echoing the exact same measurement must never inflate confidence."""
    grid = NodeGridRuntime.from_file(GRID_FILE)
    sim = ScenarioSimulator(grid)

    single_ev = [
        {"worker": "w1", "source_uri": "bench://alpha", "metric_key": "acc", "measured_value": "0.94", "claim": "verified pass"}
    ]
    echoed_ev = [
        {"worker": f"w{i}", "source_uri": "bench://alpha", "metric_key": "acc", "measured_value": "0.94", "claim": "verified pass"}
        for i in range(1, 9)
    ]
    independent_ev = [
        {"worker": "w1", "source_uri": "bench://alpha", "metric_key": "acc", "measured_value": "0.94", "claim": "verified pass"},
        {"worker": "w2", "source_uri": "bench://beta", "metric_key": "kl", "measured_value": "0.11", "claim": "independent kl check"},
    ]

    n_single = IdeaNode(node_id="n1", title="Design A", thesis="Base design", evidence=single_ev)
    n_echo = IdeaNode(node_id="n2", title="Design A", thesis="Base design", evidence=echoed_ev)
    n_indep = IdeaNode(node_id="n3", title="Design A", thesis="Base design", evidence=independent_ev)

    r_single = sim.evaluate(n_single, [])
    r_echo = sim.evaluate(n_echo, [])
    r_indep = sim.evaluate(n_indep, [])

    assert r_single["scores"]["confidence"] == r_echo["scores"]["confidence"]
    assert r_echo["duplicate_evidence_blocked"] == 7
    assert r_indep["scores"]["confidence"] > r_single["scores"]["confidence"]


def test_boundary_auto_expansion_generates_next_generation() -> None:
    """When empirical optima saturate a high bound, Boundary Auto-Expansion mints generation N+1."""
    grid = NodeGridRuntime.from_file(GRID_FILE, overrides={"mutation_rounds": 12})
    assert "mutation_rounds" in grid.saturated_axes
    expanded_grid, axes = grid.auto_expand_boundaries(["worker_concurrency"])
    assert expanded_grid.generation == grid.generation + 1
    assert "mutation_rounds" in axes
    assert "worker_concurrency" in axes
    assert expanded_grid.spec["parameters"]["mutation_rounds"]["high"] > grid.spec["parameters"]["mutation_rounds"]["high"]
    assert expanded_grid.ledger.state == "verified"


def test_persistent_swarm_cold_crash_and_stale_lease_recovery(tmp_path: Path) -> None:
    """Simulated worker crash mid-flight leaves an expired lease that is cleanly reclaimed on cold restart."""
    db_path = tmp_path / "crash_test.sqlite"
    grid = NodeGridRuntime.from_file(GRID_FILE)
    seeds = json.loads(SEEDS_FILE.read_text(encoding="utf-8"))

    # Boot 1: ingest seeds, schedule round 0, lease one task, and simulate sudden process death (no complete_task!)
    swarm_boot1 = PersistentSwarmRuntime(db_path, grid)
    swarm_boot1.ingest_seeds(seeds)
    scheduled = swarm_boot1.schedule_mutation_round(0)
    assert scheduled > 0
    leased = swarm_boot1.lease_next_task("crashed-worker-0", "idea_mutator", now_epoch=1000.0)
    assert leased is not None
    crashed_task_id = leased["task_id"]

    # Boot 2 (cold restart after TTL expires): reclaim stale lease and complete all tasks cleanly
    swarm_boot2 = PersistentSwarmRuntime(db_path, grid)
    recovery = swarm_boot2.recover_stale_leases(now_epoch=2000.0)
    assert recovery["reclaimed"] == 1
    assert recovery["dead_lettered"] == 0

    re_leased = swarm_boot2.lease_next_task("healthy-worker-1", "idea_mutator", now_epoch=2001.0)
    assert re_leased is not None
    assert re_leased["task_id"] == crashed_task_id
    res = swarm_boot2.execute_leased_task("healthy-worker-1", re_leased)
    assert res["ok"] is True

    # Idempotent re-enqueue of same round creates zero duplicate tasks
    before_total = sum(swarm_boot2.queue_status()["tasks_by_status"].values())
    swarm_boot2.schedule_mutation_round(0)
    after_total = sum(swarm_boot2.queue_status()["tasks_by_status"].values())
    assert before_total == after_total


def test_multi_round_deepening_map_elites_and_intel_export(tmp_path: Path) -> None:
    """Three deepening rounds reach depth L3+, populate multiple MAP-Elites niches, and export valid Intel JSONL."""
    db_path = tmp_path / "deepen.sqlite"
    out_jsonl = tmp_path / "elites.jsonl"
    grid = NodeGridRuntime.from_file(GRID_FILE)
    swarm = PersistentSwarmRuntime(db_path, grid)
    seeds = json.loads(SEEDS_FILE.read_text(encoding="utf-8"))
    swarm.ingest_seeds(seeds)

    report = swarm.run_persistent_rounds(rounds=3)
    assert report["tasks_completed"] >= 30
    assert report["archive"]["occupied_elites"] >= 8
    assert report["archive"]["max_depth_reached"] >= 3
    assert report["archive"]["pareto_frontier_count"] >= 1
    assert report["queue_status"]["messages"] >= 2

    emitter = IntelBitEmitter(grid, source_link="https://github.com/Amarel-Taylor-Scott/idea-mutation-swarm-harness")
    exported = emitter.export_jsonl(swarm.archive, out_jsonl)
    assert exported == len(swarm.archive.elites()[: int(grid.get("intel_export_limit"))])

    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == exported
    assert all("attributes" in r and "connections" in r and "receipt_hash" in r["attributes"] for r in lines)


def test_cli_end_to_end(tmp_path: Path) -> None:
    db_path = tmp_path / "cli_swarm.sqlite"
    out_jsonl = tmp_path / "cli_intel.jsonl"
    rc = cli_main([
        "--grid", str(GRID_FILE),
        "--db", str(db_path),
        "run",
        "--seeds", str(SEEDS_FILE),
        "--rounds", "2",
        "--export-intel", str(out_jsonl),
    ])
    assert rc == 0
    assert out_jsonl.is_file()
    assert cli_main(["--grid", str(GRID_FILE), "--db", str(db_path), "status"]) == 0
    assert cli_main(["--grid", str(GRID_FILE), "--db", str(db_path), "recover"]) == 0
