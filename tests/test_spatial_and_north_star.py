"""Tests for v0.9.0 SpatialScopeHarvester and TAEDRI North-Star runtime primitives."""

from __future__ import annotations

import json
from pathlib import Path

from idea_swarm.cli import main as cli_main
from idea_swarm.north_star_adapters import (
    BoundVerifier,
    DeterministicAdapterSynthesizer,
    DeterministicQueryDecomposer,
    MultiResolutionANNIndex,
    TypedObjectSchema,
)
from idea_swarm.spatial_harvester import SpatialScopeHarvester

SPATIAL_GRID = Path(__file__).resolve().parents[1] / "config" / "spatial_intelligence_grid.json"


def test_spatial_harvester_normalizes_multi_stream_geo_events() -> None:
    harv = SpatialScopeHarvester.from_file(SPATIAL_GRID)
    nws_cfg = next(s for s in harv.streams if s["stream_id"] == "nws_weather_alerts")
    fema_cfg = next(s for s in harv.streams if s["stream_id"] == "openfema_disasters")
    chi_cfg = next(s for s in harv.streams if s["stream_id"] == "municipal_permits_chi")

    nws_bits = harv.normalize_stream_payload(
        nws_cfg,
        {
            "features": [
                {
                    "properties": {
                        "event": "Red Flag Warning",
                        "areaDesc": "Allegheny County, PA",
                        "severity": "Extreme",
                        "urgency": "Immediate",
                        "headline": "Red Flag Warning issued for Allegheny County",
                        "description": "Critical fire weather conditions expected.",
                        "sent": "2026-12-27T04:00:00Z",
                        "geocode": {"UGC": ["PAZ021"]},
                    }
                }
            ]
        },
    )
    assert len(nws_bits) == 1
    assert nws_bits[0]["attributes"]["geo_region"]["value"] == "US-PA"
    assert nws_bits[0]["attributes"]["severity_0_100"]["value"] == 95
    assert nws_bits[0]["topic"] == "regional-intelligence"

    fema_bits = harv.normalize_stream_payload(
        fema_cfg,
        {
            "DisasterDeclarationsSummaries": [
                {
                    "disasterNumber": 4899,
                    "state": "NJ",
                    "incidentType": "Severe Storm",
                    "declarationTitle": "COASTAL STORM",
                    "declarationDate": "2026-12-02T00:00:00Z",
                    "designatedArea": "Atlantic (County)",
                }
            ]
        },
    )
    assert len(fema_bits) == 1
    assert fema_bits[0]["attributes"]["geo_region"]["value"] == "US-NJ"

    chi_bits = harv.normalize_stream_payload(
        chi_cfg,
        [{"permit_": "101055", "permit_type": "PERMIT - RENOVATION", "permit_status": "ACTIVE", "issue_date": "2026-12-20T00:00:00"}],
    )
    assert len(chi_bits) == 1
    assert chi_bits[0]["attributes"]["geo_locality"]["value"] == "Chicago"


def test_taedri_north_star_adapter_synthesizer_ann_bound_verifier_and_decomposer(capsys) -> None:
    grid = json.loads(SPATIAL_GRID.read_text(encoding="utf-8"))

    # 1. DeterministicAdapterSynthesizer (witness + caller examples + SHA-256 receipt; rejects unmapped fields)
    synth = DeterministicAdapterSynthesizer(grid)
    src = TypedObjectSchema("src.alert.v1", {"area_code": "string", "alert_level": "integer"}, {"note": "string"}, {})
    dst = TypedObjectSchema("dst.event.v1", {"geo_region": "string", "severity": "integer", "source_tier": "string"}, {}, {"source_tier": "official_gov"})
    plan = synth.synthesize(
        src,
        dst,
        aliases={"geo_region": ["area_code"], "severity": ["alert_level"]},
        examples=[({"area_code": "US-PA", "alert_level": 90}, {"geo_region": "US-PA", "severity": 90, "source_tier": "official_gov"})],
    )
    assert plan["synthesizable"] is True
    assert plan["witness_passed"] is True
    assert plan["examples_passed"] == 1
    assert plan["field_sources"] == {"geo_region": "area_code", "severity": "alert_level"}
    assert plan["defaults"] == {"source_tier": "official_gov"}

    bad_dst = TypedObjectSchema("dst.broken.v1", {"nonexistent_field": "string"}, {}, {})
    assert synth.synthesize(src, bad_dst)["synthesizable"] is False

    # 2. MultiResolutionANNIndex (SimHash LSH + exact cosine rerank)
    ann = MultiResolutionANNIndex(grid)
    ann.upsert("vec-fire", [0.9, 0.1, 0.0, 0.2])
    ann.upsert("vec-permit", [0.0, 0.9, 0.3, 0.0])
    ann.upsert("vec-quake", [0.85, 0.15, 0.05, 0.25])
    hits = ann.search([0.92, 0.08, 0.0, 0.18], top_k=2)
    assert hits[0]["id"] == "vec-fire"
    assert hits[0]["cosine"] > 0.99

    # 3. BoundVerifier cryptographically binds callable identity
    bv = BoundVerifier("check-positive-severity", lambda x: int(x.get("severity", 0)) > 0, grid)
    v_ok = bv.verify({"severity": 80})
    assert v_ok["identity_intact"] is True and v_ok["passed"] is True
    bv.fn = lambda x: True  # Tamper callable!
    v_tampered = bv.verify({"severity": 0})
    assert v_tampered["identity_intact"] is False and v_tampered["passed"] is False

    # 4. DeterministicQueryDecomposer splits compound queries cleanly
    dec = DeterministicQueryDecomposer(grid)
    parts = dec.decompose("active wildfire alerts in California and municipal building permits in Chicago vs FEMA disasters")
    assert len(parts) == 3

    # 5. CLI smoke check for decompose
    rc = cli_main(["decompose-query", "--query", "NWS weather alerts in Pennsylvania and Chicago building permits"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["subqueries"]) == 2
