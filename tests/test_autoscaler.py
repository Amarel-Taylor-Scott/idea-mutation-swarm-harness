"""Tests for v0.8.0 WarmPoolShardAutoscaler and AimdSwarmWorkerAutoscaler."""

from __future__ import annotations

import json
from pathlib import Path

from idea_swarm.autoscaler import AimdSwarmWorkerAutoscaler, WarmPoolShardAutoscaler
from idea_swarm.cli import main as cli_main

AUTO_GRID = Path(__file__).resolve().parents[1] / "config" / "autoscaler_grid.json"


def test_warm_pool_shard_autoscaler_scales_0_to_15m_bits_with_zero_downtime_and_whale_isolation() -> None:
    auto = WarmPoolShardAutoscaler.from_file(AUTO_GRID)
    # Ingest 15,000,000 bits in batches of 500,000 -> crosses both D1 65% watermark AND Vectorize 80% watermark multiple times!
    for _ in range(30):
        auto.ingest_public_batch(500000)

    rep = auto.summary()
    assert rep["total_public_bits"] == 15000000
    assert len(rep["sealed_shards"]) >= 2
    assert len(rep["warm_standby_shards"]) >= 2  # Warm standby pool stayed replenished automatically!
    assert rep["total_vector_indexes"] >= 4  # Vectorize auto-rotated at 4M safe cap!
    assert rep["provisioning_orders_emitted"] >= 2

    # Whale tenant auto-isolation
    small = auto.record_tenant_growth("ten_small", 5000)
    assert small["evicted_to_dedicated"] is False
    whale = auto.record_tenant_growth("ten_whale", 120000)
    assert whale["evicted_to_dedicated"] is True
    assert whale["assigned_db"] == "dedicated_tenant_ten_whale"


def test_aimd_worker_autoscaler_scales_up_backs_off_on_503_and_respects_budget_cap(capsys) -> None:
    ctrl = AimdSwarmWorkerAutoscaler.from_file(AUTO_GRID)

    # 1. Scale up smoothly across healthy high-backlog ticks into GitHub Actions matrix & AWS Fargate Spot
    tiers_seen = set()
    for _ in range(15):
        st = ctrl.step(queue_depth=2500, p95_latency_ms=320, error_rate_pct=0.0, daily_spend_cents=100)
        tiers_seen.add(st["active_burst_tier"])
    assert "tier_1_local_systemd" in tiers_seen
    assert "tier_2_github_actions_matrix" in tiers_seen
    assert "tier_3_aws_fargate_spot" in tiers_seen
    peak_workers = ctrl.current_workers
    peak_pace = ctrl.current_pace_ms

    # 2. Sudden 503/429 error spike -> immediate multiplicative decrease & pace doubling!
    back = ctrl.step(queue_depth=2500, p95_latency_ms=2200, error_rate_pct=8.0, daily_spend_cents=100)
    assert back["action"] == "multiplicative_decrease_backpressure"
    assert back["workers"] == peak_workers // 2
    assert back["pace_ms"] == peak_pace * 2

    # 3. Hard daily budget ceiling blocks paid AWS Fargate Spot tier even under massive backlog!
    capped = ctrl.step(queue_depth=5000, p95_latency_ms=250, error_rate_pct=0.0, daily_spend_cents=3000)
    assert capped["budget_exhausted_cloud_blocked"] is True
    assert capped["workers"] <= ctrl.get_param("max_free_ci_workers")
    assert capped["active_burst_tier"] != "tier_3_aws_fargate_spot"

    # 4. CLI autoscale-sim smoke check
    rc = cli_main(["autoscale-sim", "--total-bits", "15000000"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["storage_autoscale"]["total_public_bits"] == 15000000
