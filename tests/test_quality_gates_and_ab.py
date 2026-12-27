"""Tests for v1.0.0 TraceToRegressionCompiler, MutationKillVerifier, ResourceLeakGuard, and IntelUsefulnessABHarness."""

from __future__ import annotations

import json
from pathlib import Path

from idea_swarm.persistent_swarm import PersistentSwarmRuntime
from idea_swarm.grid_runtime import NodeGridRuntime
from idea_swarm.quality_gates import (
    MutationKillVerifier,
    ResourceLeakGuard,
    TraceToRegressionCompiler,
)
from idea_swarm.usefulness_benchmark import IntelUsefulnessABHarness

Q_GRID = Path(__file__).resolve().parents[1] / "config" / "quality_and_ab_benchmark_grid.json"
SWARM_GRID = Path(__file__).resolve().parents[1] / "config" / "mutation_swarm_grid.json"


def test_trace_to_regression_compiler_redacts_secrets_and_deduplicates(tmp_path: Path) -> None:
    grid = json.loads(Q_GRID.read_text(encoding="utf-8"))
    comp = TraceToRegressionCompiler(grid)
    spans = [
        {"operation": "ask", "status": "ok", "verifier_verdict": "pass", "input_hash": "a1", "output_hash": "b1"},
        {
            "operation": "ingest_file",
            "actor": "worker-1",
            "status": "error",
            "verifier_verdict": "fail",
            "input_hash": "a2",
            "output_hash": "b2",
            "metadata": {"path": "/home/" + "secretuser/file.txt", "key": "tl_live_" + "1234567890abcdef", "email": "ops@example.com"},
        },
        {
            "operation": "ingest_file",
            "actor": "worker-1",
            "status": "error",
            "verifier_verdict": "fail",
            "input_hash": "a2",
            "output_hash": "b2",
            "metadata": {},
        },
    ]
    out_p = tmp_path / "fixtures.json"
    rep = comp.compile_fixtures(spans, out_path=out_p)
    assert rep["spans_inspected"] == 3
    assert rep["regression_fixtures_compiled"] == 1
    meta = rep["fixtures"][0]["redacted_metadata"]
    assert "secretuser" not in meta["path"]
    assert "tl_live_" not in meta["key"]
    assert "ops@example.com" not in meta["email"]
    assert out_p.exists()


def test_mutation_kill_verifier_catches_weak_suites_and_passes_strong_suites() -> None:
    grid = json.loads(Q_GRID.read_text(encoding="utf-8"))
    mkv = MutationKillVerifier(grid)

    def healthy_clamp(x: int) -> int:
        return max(0, min(100, x))

    mutants = [
        ("drop_upper_bound", lambda x: max(0, x)),
        ("drop_lower_bound", lambda x: min(100, x)),
        ("always_zero", lambda x: 0),
    ]
    strong_suite = lambda fn: fn(50) == 50 and fn(-5) == 0 and fn(150) == 100
    weak_suite = lambda fn: fn(50) == 50  # misses both bounds!

    res_strong = mkv.run_gate(healthy_clamp, mutants, strong_suite)
    assert res_strong["gate_passed"] is True
    assert res_strong["mutation_kill_pct"] == 100.0

    res_weak = mkv.run_gate(healthy_clamp, mutants, weak_suite)
    assert res_weak["gate_passed"] is False
    assert len(res_weak["mutants_survived"]) == 2


def test_resource_leak_guard_verifies_sqlite_swarm_zero_fd_leak(tmp_path: Path) -> None:
    grid = json.loads(Q_GRID.read_text(encoding="utf-8"))
    guard = ResourceLeakGuard(grid)
    sgrid = NodeGridRuntime.from_file(SWARM_GRID)
    db_path = tmp_path / "fd_check.sqlite"

    def workload() -> None:
        rt = PersistentSwarmRuntime(db_path, sgrid)
        for i in range(40):
            rt.enqueue_task("mutate_and_verify", "idea_mutator", {"i": i}, f"idem-{i}")
            t = rt.lease_next_task("w-0", "idea_mutator")
            if t:
                rt.complete_task(t["task_id"], "w-0", "rcpt")

    rep = guard.audit_callable(workload)
    assert rep["leak_free"] is True


def test_intel_usefulness_ab_harness_scores_ask_and_geo_paired_lift() -> None:
    harness = IntelUsefulnessABHarness.from_file(Q_GRID)
    t_ask = harness.tasks[0]
    t_geo = next(t for t in harness.tasks if t["endpoint"] == "geo")

    r1 = harness.evaluate_task_response(
        t_ask,
        {"found": [{"title": "Three.js r188 HDRLoader UnrealBloomPass OutputPass render pass", "match": 95, "source": "https://threejs.org/docs/"}]},
        latency_ms=420,
    )
    r2 = harness.evaluate_task_response(
        t_geo,
        {"events": [{"title": "FEMA Declaration #4967: SEVERE STORMS", "summary": "Official disaster declaration", "source": "https://www.fema.gov/disaster/declarations", "tags": ["fema"]}]},
        latency_ms=190,
    )
    summary = harness.summarize_rows([r1, r2])
    assert summary["usable_floor_pass_count"] == 2
    assert summary["mean_paired_lift"] > 50.0
    assert summary["treatment_shrinkage_adjusted_score"] > summary["control_mean_score"]
