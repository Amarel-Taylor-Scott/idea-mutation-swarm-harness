"""Tests for v1.1.0 ColdLakeAndBuildKitClient, OutcomeReceiptLearner, and 24-stream declarative SpatialScopeHarvester."""

from __future__ import annotations

from pathlib import Path

from idea_swarm.cold_lake_and_outcomes import ColdLakeAndBuildKitClient, OutcomeReceiptLearner
from idea_swarm.spatial_harvester import SpatialScopeHarvester

CFG_DIR = Path(__file__).resolve().parents[1] / "config"


def test_outcome_receipt_learner_deduplicates_echoing_sources_and_applies_shrinkage() -> None:
    learner = OutcomeReceiptLearner.from_file(CFG_DIR / "cold_lake_and_outcomes_grid.json")
    for _ in range(5):
        learner.record_outcome("bit-1", "worked", "worker-echo-A", "python")
    s1 = learner.summarize_bit("bit-1")
    assert s1["unique_sources"] == 1
    assert s1["counts"]["worked"] == 1
    assert s1["shrinkage_adjusted_reliability"] < 70.0

    learner.record_outcome("bit-1", "worked", "worker-independent-B", "python")
    learner.record_outcome("bit-1", "worked", "worker-independent-C", "python")
    s3 = learner.summarize_bit("bit-1")
    assert s3["unique_sources"] == 3
    assert s3["shrinkage_adjusted_reliability"] > s1["shrinkage_adjusted_reliability"]


def test_cold_lake_local_shard_matcher_runs_with_zero_d1_queries() -> None:
    client = ColdLakeAndBuildKitClient.from_file(CFG_DIR / "cold_lake_and_outcomes_grid.json")
    manifest = {
        "pypi_packages": {"pandas": {"key": "cold-lake/taedri/v1/pypi/pandas.json", "count": 2}},
        "concept_buckets": {"auth": {"key": "cold-lake/taedri/v1/concepts/auth.json", "indexed_count": 1}},
    }
    shards = {
        "cold-lake/taedri/v1/pypi/pandas.json": {
            "items": [
                {"id": "pypi:pandas.merge", "title": "pandas.merge", "pkg": "pandas", "input_edge": "(left, right)", "output_edge": "DataFrame"},
                {"id": "pypi:pandas.concat", "title": "pandas.concat", "pkg": "pandas", "input_edge": "(objs)", "output_edge": "DataFrame"},
            ]
        }
    }
    res = client.search_local_cold_lake(manifest, shards, "pandas merge")
    assert res["d1_queries_used"] == 0
    assert res["count"] >= 1
    assert res["items"][0]["title"] == "pandas.merge"


def test_spatial_harvester_declarative_row_mapping_covers_24_live_streams() -> None:
    harv = SpatialScopeHarvester.from_file(CFG_DIR / "spatial_intelligence_grid.json")
    assert len(harv.streams) == 24
    philly_cfg = next(s for s in harv.streams if s["stream_id"] == "municipal_permits_philly")
    bits = harv.normalize_stream_payload(
        philly_cfg,
        {
            "rows": [
                {
                    "permitnumber": "ZP-2026-001",
                    "address": "1500 MARKET ST",
                    "permittype": "ZONING",
                    "typeofwork": "NEWCON",
                    "permitissuedate": "2026-12-26T12:00:00Z",
                    "status": "ISSUED",
                }
            ]
        },
    )
    assert len(bits) == 1
    assert "Philadelphia Permit ZP-2026-001" in bits[0]["title"]
    assert bits[0]["attributes"]["geo_region"]["value"] == "US-PA"
