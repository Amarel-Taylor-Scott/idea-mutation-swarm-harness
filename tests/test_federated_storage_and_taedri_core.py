"""Tests for v0.7.0 FederatedStorageRouter and distilled TAEDRI + Baltor core mechanisms."""

from __future__ import annotations

import json
from pathlib import Path

from idea_swarm.cli import main as cli_main
from idea_swarm.federated_storage import FederatedStorageRouter
from idea_swarm.taedri_baltor_mechanisms import (
    ChainFusionCompiler,
    DeterministicRepresentationExpander,
    FencedLeaseAndBarrenLoopGuard,
    NegativeTwinNogoodLedger,
    SubgraphMemoizationCache,
    WinnersCurseShrinkageEstimator,
)

FED_GRID = Path(__file__).resolve().parents[1] / "config" / "federated_storage_and_taedri_grid.json"


def test_federated_storage_router_trust_zones_egress_and_integrity(capsys) -> None:
    router = FederatedStorageRouter.from_file(FED_GRID)

    # 1. Public high-QPS small JSONL -> R2 primary + GitHub/HF free mirrors; blocks Google Drive & S3 egress!
    payload = b'{"id":"bit-1","title":"Verified API Contract"}\n'
    m_pub = router.plan_placement("public-feed-pack", payload, visibility="public", artifact_format="jsonl", expected_rpm=300)
    assert m_pub.primary_provider == "cloudflare_r2"
    mirror_ids = [m["provider_id"] for m in m_pub.mirrors]
    assert "github_raw" in mirror_ids
    assert "gdrive_private_vault" in m_pub.rejected_providers
    assert "aws_s3_etl" in m_pub.rejected_providers
    assert m_pub.baltor_blob_relpath.startswith("blobs/sha256/")

    # 2. Private tenant artifact -> R2 + S3 + Private Drive Vault; Trust-Zone firewall blocks GitHub & HuggingFace!
    m_priv = router.plan_placement("tenant-secret-export", payload, visibility="private", artifact_format="jsonl", expected_rpm=10)
    assert m_priv.primary_provider == "cloudflare_r2"
    priv_mirrors = [m["provider_id"] for m in m_priv.mirrors]
    assert "aws_s3_etl" in priv_mirrors
    assert "gdrive_private_vault" in priv_mirrors
    assert "github_raw" in m_priv.rejected_providers
    assert "huggingface_parquet" in m_priv.rejected_providers

    # 3. Cryptographic SHA-256 verification catches tampered mirror bytes
    assert router.verify_mirror_bytes(m_pub, payload)["verified"] is True
    assert router.verify_mirror_bytes(m_pub, payload + b"x")["verified"] is False

    # 4. CLI storage-route smoke check
    rc = cli_main(["storage-route", "--artifact-id", "demo-lake", "--visibility", "public", "--format", "parquet", "--size-mb", "120", "--rpm", "200"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["primary_provider"] == "cloudflare_r2"
    assert "github_raw" in out["rejected_providers"]


def test_taedri_chain_fusion_shrinkage_nogood_and_memoization() -> None:
    grid = json.loads(FED_GRID.read_text(encoding="utf-8"))

    # 1. Chain Fusion: chained typed edges -> 'fusion'; non-chained -> 'kit'
    catalog = {
        "b_fetch": {"input_types": ["Query"], "output_types": ["RawDocs"]},
        "b_rank": {"input_types": ["RawDocs"], "output_types": ["RankedBits"]},
        "b_export": {"input_types": ["RankedBits"], "output_types": ["JsonlFeed"]},
        "b_style": {"input_types": ["ColorPalette"], "output_types": ["ShaderGrade"]},
    }
    fuser = ChainFusionCompiler(grid)
    cands = fuser.compile_candidates(
        [
            ["b_fetch", "b_rank", "b_export"],
            ["b_fetch", "b_rank", "b_export"],
            ["b_fetch", "b_style"],
            ["b_fetch", "b_style"],
        ],
        catalog,
    )
    by_members = {tuple(c["members"]): c for c in cands}
    assert by_members[("b_fetch", "b_rank", "b_export")]["composition_kind"] == "fusion"
    assert by_members[("b_fetch", "b_rank", "b_export")]["cards_saved_per_retrieval"] == 2
    assert by_members[("b_fetch", "b_style")]["composition_kind"] == "kit"

    # 2. Winner's-Curse shrinkage penalizes lucky 1-trial wide-breadth selection vs verified multi-trial
    est = WinnersCurseShrinkageEstimator(grid)
    lucky = est.adjusted_score(observed_mean=95.0, n_trials=1, candidate_breadth=50)
    proven = est.adjusted_score(observed_mean=90.0, n_trials=12, candidate_breadth=4)
    assert proven["uncertainty_adjusted_score"] > lucky["uncertainty_adjusted_score"]

    # 3. Negative-Twin Nogood ledger flags repeated regime failures
    ng = NegativeTwinNogoodLedger(grid)
    for _ in range(4):
        ng.record_trial("bit-naive-sort", "streaming_10m_rows", succeeded=False, reason="oom_timeout")
    check = ng.check_nogood("bit-naive-sort", "streaming_10m_rows")
    assert check["is_nogood"] is True
    assert check["failure_rate_pct"] == 100

    # 4. Exact Sub-Graph Memoization byte-identical hit tracking
    memo = SubgraphMemoizationCache(grid)
    calls = {"n": 0}

    def transform(x):
        calls["n"] += 1
        return {"doubled": [v * 2 for v in x]}

    out1, hit1, k1 = memo.execute_or_reuse("vec_norm", [1, 2, 3], "grid-v1", transform)
    out2, hit2, k2 = memo.execute_or_reuse("vec_norm", [1, 2, 3], "grid-v1", transform)
    assert hit1 is False and hit2 is True and k1 == k2 and out1 == out2 and calls["n"] == 1
    assert memo.stats()["hit_rate_pct"] == 50.0


def test_baltor_fenced_lease_barren_loop_guard_and_representation_ablation() -> None:
    grid = json.loads(FED_GRID.read_text(encoding="utf-8"))

    # 1. Monotonic fencing token stops zombie worker writes + barren-loop circuit breaker trips cleanly
    guard = FencedLeaseAndBarrenLoopGuard(grid)
    tok1 = guard.issue_fenced_lease("task-42")
    assert guard.validate_fenced_write("task-42", tok1) is True
    tok2 = guard.issue_fenced_lease("task-42")  # reclaimed after crash!
    assert guard.validate_fenced_write("task-42", tok1) is False  # zombie rejected!
    assert guard.validate_fenced_write("task-42", tok2) is True

    tripped = False
    for _ in range(4):
        st = guard.record_tick("duplicate_selection", selected_item_id="stuck-item-9")
        tripped = st["circuit_breaker_tripped"]
    assert tripped is True

    # 2. Multi-plane deterministic representation expansion gated on held-out recall ablation
    exp = DeterministicRepresentationExpander(grid)
    corpus = [
        {
            "id": "bit-a",
            "title": "Alpha Router",
            "text": "Routes edge traffic cleanly.",
            "input_types": ["HttpRequest"],
            "output_types": ["ShardRoute"],
            "cautions": ["avoid direct s3 internet egress"],
            "labels": ["cloudflare-r2", "zero-egress"],
        },
        {
            "id": "bit-b",
            "title": "Beta Store",
            "text": "Stores relational rows.",
            "input_types": ["SqlRow"],
            "output_types": ["Receipt"],
            "cautions": ["single db 10gb ceiling"],
            "labels": ["sqlite-wal", "sharded-d1"],
        },
    ]
    frozen_queries = [
        ("avoid direct s3 internet egress zero egress", "bit-a"),
        ("single db 10gb ceiling sharded d1", "bit-b"),
    ]
    abl = exp.gate_ablation(frozen_queries, corpus, co_usage_map={"bit-a": ["vectorize"]})
    assert abl["expanded_top1_pct"] == 100.0
    assert abl["lift_pct"] > 0.0
    assert abl["promote_planes"] is True
