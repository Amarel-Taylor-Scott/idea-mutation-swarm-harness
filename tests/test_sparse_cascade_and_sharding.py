"""Tests for v0.6.0 SparseLatticeCascadeEngine and BeyondTenGbShardedRouter."""

from __future__ import annotations

import json
from pathlib import Path

from idea_swarm.cli import main as cli_main
from idea_swarm.sparse_cascade_and_sharding import (
    BeyondTenGbShardedRouter,
    SparseLatticeCascadeEngine,
)

SHARD_GRID = Path(__file__).resolve().parents[1] / "config" / "sparse_cascade_and_sharding_grid.json"


def test_sparse_lattice_cascade_lossless_factorization_and_lazy_delta() -> None:
    eng = SparseLatticeCascadeEngine.from_file(SHARD_GRID)
    rep = eng.compression_report()
    assert rep["raw_cartesian_cells"] == 3773952
    assert rep["after_runtime_axes_stripped"] == 314496
    assert rep["canonical_core_bits"] == 776
    assert rep["total_factored_bits"] == 2776
    assert rep["compression_ratio_x"] > 1000.0
    assert rep["raw_naive_d1_gb"] > 30.0
    assert rep["factored_hot_index_d1_mb"] < 5.0

    # Populate compact cascade layers
    eng.put_universal_slot("licensing_and_registrations", {"rule": "Verify active trade license before job dispatch"})
    eng.put_universal_slot("accounting_ledger_system", {"rule": "Reconcile job costing weekly"})
    eng.put_universal_probe("permit_and_license_link", {"check": "Cross-check license expiration date"})
    eng.put_archetype_slot("construction_trade", "licensing_and_registrations", {"bond_required": True})
    eng.put_archetype_slot("construction_trade", "accounting_ledger_system", {"software": ["QuickBooks", "Xero"]})
    eng.put_jurisdiction_slot("US-PA", "licensing_and_registrations", {"state_registry": "PA HIC Registration"})
    eng.put_intersection_delta("construction_trade", "US-PA", "licensing_and_registrations", {"threshold_usd": 5000})

    # 1. Jurisdiction-varying slot WITH state + intersection delta -> high confidence, no gap materialization needed
    r_pa = eng.resolve_cell("construction_trade", "US-PA", "licensing_and_registrations", "permit_and_license_link")
    assert r_pa["resolved_confidence"] >= 90
    assert r_pa["materialize_delta_needed"] is False
    assert r_pa["resolved_payload"]["state_registry"] == "PA HIC Registration"
    assert r_pa["resolved_payload"]["threshold_usd"] == 5000

    # 2. Jurisdiction-varying slot MISSING state override -> triggers lazy cache-on-miss materialization
    r_nv = eng.resolve_cell("construction_trade", "US-NV", "licensing_and_registrations", "permit_and_license_link")
    assert r_nv["resolved_confidence"] < 70
    assert r_nv["materialize_delta_needed"] is True

    # 3. Non-jurisdiction-varying slot (accounting_ledger_system) resolves >= 70 cleanly for ANY state without 52 duplicates!
    r_acct = eng.resolve_cell("construction_trade", "US-NV", "accounting_ledger_system", "permit_and_license_link")
    assert r_acct["jurisdiction_sensitive_slot"] is False
    assert r_acct["resolved_confidence"] >= 70
    assert r_acct["materialize_delta_needed"] is False


def test_beyond_10gb_sharded_router_hot_cold_split_and_scale_tiers(capsys) -> None:
    router = BeyondTenGbShardedRouter.from_file(SHARD_GRID)

    # 1. Domain-partitioned shard routing
    s_pkg = router.route_bit_shard({"id": "b1", "topic": "pypi-api-contracts", "kind": "code", "labels": ["pypi"]})
    s_gov = router.route_bit_shard({"id": "b2", "topic": "ecfr-regulations", "kind": "rule", "labels": ["osha", "permits"]})
    assert s_pkg["shard_id"] == "shard_00_packages"
    assert s_gov["shard_id"] == "shard_02_gov_rules"

    # 2. Bounded fan-out query routing
    q_shards = router.route_query_shards("pypi python packages api")
    assert q_shards[0]["shard_id"] == "shard_00_packages"
    assert len(q_shards) <= 3

    # 3. Hot-D1 / Cold-R2 split shrinks D1 payload drastically
    big_bit = {
        "id": "bit-heavy-001",
        "title": "Heavy Package Contract",
        "short": "Short summary of contract.",
        "topic": "pypi-api-contracts",
        "kind": "code",
        "level": 92,
        "at": "2026-12-27",
        "link": "https://pypi.org/project/anyio/",
        "text": "Detailed multi-paragraph technical specification and usage rules. " * 25,
        "example": "import anyio\n" + ("# step example line\n" * 20),
        "example_lang": "python",
        "attributes": {"package": {"value": "anyio"}, "input_types": {"value": "Callable"}, "output_types": {"value": "None"}},
        "connections": [{"to": "meta-dir:master-index", "kind": "belongs_to", "strength": 90}],
    }
    split = router.split_hot_cold(big_bit)
    assert split["d1_reduction_ratio_x"] > 3.0
    assert "text" not in split["hot_d1_row"]
    assert "text" in split["cold_r2_payload"]
    assert split["cold_r2_key"].startswith("cas/bits/")

    # 4. Multi-scale projection proves Hot/Cold + Sharding solves 1M, 3.77M, 10M, 50M cleanly
    tiers = router.project_scale_tiers([1000000, 3773952, 10000000, 50000000])
    assert tiers[0]["shards_needed_with_r2_split"] == 1
    assert tiers[1]["exceeds_single_10gb_d1"] is True
    assert tiers[1]["shards_needed_with_r2_split"] == 1
    assert tiers[2]["shards_needed_with_r2_split"] == 2
    assert tiers[3]["shards_needed_with_r2_split"] == 9
    assert tiers[3]["vectorize_indexes_needed"] == 13

    # 5. CLI smoke check
    rc = cli_main(["cascade-plan"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["lattice_compression"]["raw_cartesian_cells"] == 3773952
    assert len(out["beyond_10gb_projections"]) == 4
