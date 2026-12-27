"""Tests for v0.5.0 BitMutatorHarness, UserScopedRetrievalEngine, SiteIndexBandit, DemandLatticeGapHarvester, and ScaleArchitecturePlanner."""

from __future__ import annotations

import json
from pathlib import Path

from idea_swarm.bit_mutator_harness import BitMutatorHarness
from idea_swarm.cli import main as cli_main
from idea_swarm.research_routine_harness import (
    DemandLatticeGapHarvester,
    ScaleArchitecturePlanner,
    SiteIndexBandit,
)
from idea_swarm.tracer import TraceRecorder
from idea_swarm.user_retrieval import UserRetrievalProfile, UserScopedRetrievalEngine

SCALE_GRID = Path(__file__).resolve().parents[1] / "config" / "scale_1m_and_site_index_grid.json"


def test_bit_mutator_diagnoses_enriches_and_emits_traced_patches(tmp_path: Path) -> None:
    harness = BitMutatorHarness.from_file(SCALE_GRID)
    thin_bit = {
        "id": "bit-three-gpu-pathtracer",
        "title": "three-gpu-pathtracer HDRLoader",
        "text": "Open-source Three.js v0.188.0 WebGL path tracer using HDRLoader and 16 ms frame budget for progressive rendering.",
        "link": "https://github.com/gkjohnson/three-gpu-pathtracer",
        "kind": "repository",
        "topic": "three-render-studies",
    }
    tracer = TraceRecorder("tr-mut", 16, 1000, jsonl_path=tmp_path / "mut.jsonl")
    rep = harness.batch_mutate([thin_bit], tracer=tracer)
    assert rep["scanned"] == 1
    assert rep["promoted_count"] == 1
    assert rep["total_score_gain"] > 0
    patch = rep["patches"][0]
    assert patch["id"] == "bit-three-gpu-pathtracer"
    assert "three gpu pathtracer" in patch["other_names"]
    assert "hdr loader" in patch["other_names"]
    assert len(patch["asked_as"]) >= 3
    assert patch["attributes"]["primary_host"]["value"] == "github.com"
    assert patch["attributes"]["version"]["value"] == "v0.188.0"
    assert tracer.summarize()["span_count"] == 1


def test_user_scoped_retrieval_enforces_zero_leak_contextual_ranking_and_anti_inflation() -> None:
    engine = UserScopedRetrievalEngine.from_file(SCALE_GRID)
    corpus = [
        {
            "id": "pub-rust-engine",
            "title": "Bevy ECS Data-Driven 3D Game Rendering Engine v0.18",
            "text": "Rust Entity Component System 3D rendering engine with parallel schedule execution and WGSL shaders.",
            "link": "https://github.com/bevyengine/bevy",
            "topic": "game-engines",
            "trust_zone": "public_intel",
            "level": 92,
            "at": "2026-12-20",
            "asked_as": ["rust ecs game rendering engine"],
        },
        {
            "id": "pub-js-engine",
            "title": "Three.js r188 HDRLoader 3D Game Rendering Engine",
            "text": "JavaScript WebGL and WebGPU 3D game rendering engine with HDRLoader and ACESFilmic tone mapping.",
            "link": "https://threejs.org/docs/",
            "topic": "game-engines",
            "trust_zone": "public_intel",
            "level": 92,
            "at": "2026-12-22",
            "asked_as": ["javascript 3d game rendering engine"],
        },
        {
            "id": "priv-ten-a-client-1",
            "title": "Client One Custom Shader Spec",
            "text": "Private rendering engine shader settings for client one only.",
            "link": "https://intel.teleionlabs.com/own",
            "topic": "client-specs",
            "trust_zone": "tenant_client_namespace",
            "tenant_id": "ten_alpha",
            "client_id": "cli_01",
            "level": 95,
            "at": "2026-12-25",
        },
        {
            "id": "priv-ten-a-client-2",
            "title": "Client Two Secret Shader Pricing",
            "text": "Confidential engine rendering quote for client two only.",
            "link": "https://intel.teleionlabs.com/own",
            "topic": "client-specs",
            "trust_zone": "tenant_client_namespace",
            "tenant_id": "ten_alpha",
            "client_id": "cli_02",
            "level": 95,
            "at": "2026-12-25",
        },
        {
            "id": "priv-ten-b",
            "title": "Tenant Beta Private Engine Architecture",
            "text": "Completely separate tenant engine notes.",
            "link": "https://intel.teleionlabs.com/own",
            "topic": "internal",
            "trust_zone": "tenant_private_brain",
            "tenant_id": "ten_beta",
            "level": 95,
            "at": "2026-12-25",
        },
    ]

    # 1. Hard tenant & client isolation check (zero cross-tenant or cross-client leakage)
    prof_a1 = UserRetrievalProfile(
        profile_id="u-alpha-c1",
        tenant_id="ten_alpha",
        client_id="cli_01",
        allowed_zones=["public_intel", "tenant_private_brain", "tenant_client_namespace"],
        preferred_languages=["rust"],
        preferred_stack=["ecs", "wgsl"],
    )
    res_a1 = engine.search("rendering engine shader", corpus, prof_a1, today_iso="2026-12-27")
    returned_ids = {r["id"] for r in res_a1["results"]}
    assert "priv-ten-a-client-1" in returned_ids
    assert "priv-ten-a-client-2" not in returned_ids
    assert "priv-ten-b" not in returned_ids
    assert res_a1["trust_zone_blocked_count"] == 2

    # 2. Same query, different user profiles -> contextual applicability shifts without distorting factual confidence
    prof_rust = UserRetrievalProfile(profile_id="u-rust", tenant_id="pub", preferred_languages=["rust"], preferred_stack=["ecs", "bevy"])
    prof_js = UserRetrievalProfile(profile_id="u-js", tenant_id="pub", preferred_languages=["javascript"], preferred_stack=["webgl", "three"])
    r_rust = engine.search("game rendering engine", corpus, prof_rust, today_iso="2026-12-27")
    r_js = engine.search("game rendering engine", corpus, prof_js, today_iso="2026-12-27")
    assert r_rust["results"][0]["id"] == "pub-rust-engine"
    assert r_js["results"][0]["id"] == "pub-js-engine"
    assert r_rust["results"][0]["axes"]["confidence"] == 92
    assert r_js["results"][0]["axes"]["confidence"] == 92

    # 3. Duplicate-evidence anti-inflation on outcome receipts
    fb1 = engine.record_outcome_receipt("u-rust", "pub-rust-engine", "worked", "run-receipt-sha-001")
    fb2 = engine.record_outcome_receipt("u-rust", "pub-rust-engine", "worked", "run-receipt-sha-001")
    assert fb1["recorded"] is True
    assert fb2["duplicate_suppressed"] is True
    assert fb1["net_adjustment"] == fb2["net_adjustment"]

    # 4. Federated external fallback triggers automatically on zero/weak local hits
    r_miss = engine.search("quantum cryopump helium valve regulation", corpus, prof_rust, today_iso="2026-12-27")
    assert r_miss["external_fallback_triggered"] is True
    assert len(r_miss["external_fallback_sources"]) == 3


def test_site_index_bandit_demand_lattice_and_1m_scale_planner(tmp_path: Path, capsys) -> None:
    bandit = SiteIndexBandit.from_file(SCALE_GRID)
    # Give every source 1 pull, making pypi high-yield and gitlab blocked
    for sid in list(bandit.sources):
        if sid == "pypi-json-api":
            bandit.record_outcome(sid, accepted_bits=50, blocked_requests=0)
        elif sid == "gitlab-public-projects":
            bandit.record_outcome(sid, accepted_bits=0, blocked_requests=40)
        else:
            bandit.record_outcome(sid, accepted_bits=10, blocked_requests=5)
    picks = bandit.select_next_sources(count=3)
    assert picks[0]["source_id"] == "pypi-json-api"
    assert all(p["source_id"] != "gitlab-public-projects" for p in picks)

    harvester = DemandLatticeGapHarvester.from_file(SCALE_GRID)
    assert harvester.total_lattice_cells() == 3773952
    probes = harvester.sample_stratified_probes(seed=7, batch_size=10)
    assert len(probes) == 10
    eval_rows = [{**p, "top_match_score": 45 if i % 2 == 0 else 82} for i, p in enumerate(probes)]
    gap_rep = harvester.detect_gaps(eval_rows)
    assert gap_rep["gap_count"] == 5
    assert gap_rep["covered_count"] == 5

    planner = ScaleArchitecturePlanner.from_file(SCALE_GRID)
    plan = planner.build_plan(target_bits=1200000)
    assert plan["target_public_bits"] == 1200000
    assert plan["required_d1_shards"] >= 1
    assert plan["yield_covers_target"] is True
    assert plan["site_index_total_yield_bits"] >= 1200000

    # CLI end-to-end smoke check for scale-plan & mutate-bits
    rc = cli_main(["scale-plan", "--target-bits", "1200000"])
    assert rc == 0
    out_sp = json.loads(capsys.readouterr().out)
    assert out_sp["demand_lattice_capacity"] == 3773952

    bits_file = tmp_path / "sample_bits.json"
    bits_file.write_text(
        json.dumps([{"id": "b1", "title": "camelCase-lib", "text": "v1.2.3 fast engine.", "link": "https://pypi.org/project/anyio/"}]),
        encoding="utf-8",
    )
    rc2 = cli_main(["mutate-bits", "--input", str(bits_file)])
    assert rc2 == 0
    out_mb = json.loads(capsys.readouterr().out)
    assert out_mb["promoted_count"] == 1
