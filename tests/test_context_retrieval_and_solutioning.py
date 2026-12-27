"""Tests for v1.2.0 ContextAwareMultiPlaneRetriever, PromptContextProfiler, EmbeddingSpaceRegistry, and TypedDagRouteSolver."""

from __future__ import annotations

import json
from pathlib import Path

from idea_swarm.context_retrieval_and_solutioning import (
    ContextAwareMultiPlaneRetriever,
    EmbeddingSpace,
    EmbeddingSpaceRegistry,
    PromptContextProfiler,
    TypedDagRouteSolver,
)

CFG_DIR = Path(__file__).resolve().parents[1] / "config"
CTX_GRID = CFG_DIR / "context_retrieval_and_solutioning_grid.json"
SPATIAL_GRID = CFG_DIR / "spatial_intelligence_grid.json"


def test_embedding_space_registry_fails_closed_on_mismatch_and_allows_matryoshka() -> None:
    reg = EmbeddingSpaceRegistry.from_file(CTX_GRID)
    full = EmbeddingSpace("bge-m3", "v1", 1024, "l2", "cosine", matryoshka_prefixes=(256, 512))
    trunc = EmbeddingSpace("bge-m3", "v1", 256, "l2", "cosine")
    other = EmbeddingSpace("potion-base-8M", "v1", 256, "l2", "cosine")

    same = reg.check_compatibility(full, full)
    assert same["compatible"] is True and same["mode"] == "exact_space_match"

    mat = reg.check_compatibility(trunc, full)
    assert mat["compatible"] is True and mat["mode"] == "matryoshka_prefix_truncation"

    bad = reg.check_compatibility(other, full)
    assert bad["compatible"] is False and bad["mode"] == "space_mismatch_fail_closed"


def test_context_aware_retriever_improves_precision_enforces_facets_and_never_inflates_confidence() -> None:
    retriever = ContextAwareMultiPlaneRetriever.from_file(CTX_GRID)
    corpus = [
        {
            "id": "generic-sqlite-blog",
            "title": "SQLite overview tutorial for beginners",
            "text": "Learn basic SQLite commands and cloud hosted API setup.",
            "kind": "note",
            "level": 80,
            "link": "https://example.org/sqlite",
            "facets": {"execution_mode": "hybrid", "determinism": "stochastic", "locality": "api_calling", "effects": ["network"], "cost_class": "metered"},
        },
        {
            "id": "nogood-sqlite-fd-leak",
            "title": "Nogood: Python with sqlite3.connect() Leaks OS File Descriptors",
            "text": "Wrap sqlite3.connect in contextmanager with finally conn.close() to stop Errno 24 in offline local workers.",
            "kind": "nogood",
            "level": 78,
            "link": "https://docs.python.org/3/library/sqlite3.html",
            "facets": {"execution_mode": "code_only", "determinism": "deterministic", "locality": "local_machine", "effects": ["pure"], "cost_class": "free"},
            "planes": {"limitations": "sqlite3 with statement does not close OS descriptors", "anti_pattern": "bare with sqlite3.connect"},
        },
        {
            "id": "austin-storm-permits",
            "title": "Austin Municipal Permits & Storm Response Routine",
            "text": "Daily Austin permit tracking and vendor invoice price-creep audit.",
            "kind": "protocol",
            "level": 90,
            "link": "https://data.austintexas.gov/",
            "facets": {"execution_mode": "code_only", "determinism": "deterministic", "locality": "local_machine", "effects": ["pure"], "cost_class": "free"},
        },
    ]

    res = retriever.search_contextual(
        "fix sqlite3 errno 24 too many open files offline deterministic zero llm",
        corpus,
        user_profile={"stack": ["python"], "prompt_preferences": ["prefer_primary_sources"]},
    )
    # Offline + zero-llm facets MUST exclude the api_calling/hybrid record fail-closed
    assert res["filtered_out_by_facets"] == 1
    top = res["results"][0]
    assert top["id"] == "nogood-sqlite-fd-leak"
    # Strict anti-inflation rule: confidence stays strictly at the item's factual level (78), never inflated!
    assert top["axes"]["confidence"] == 78
    assert top["axes"]["applicability"] > 80
    assert res["profile"]["intent_mode"] == "debug_or_avoid_trap"


def test_typed_dag_route_solver_composes_multi_hop_route_with_automatic_adapter_bridge() -> None:
    ctx_spec = json.loads(CTX_GRID.read_text(encoding="utf-8"))
    sp_spec = json.loads(SPATIAL_GRID.read_text(encoding="utf-8"))
    solver = TypedDagRouteSolver(ctx_spec, sp_spec)

    schemas = {
        "RawGovAlert": {"type_id": "RawGovAlert", "required": {"area_code": "string", "sev": "integer"}},
        "GeoHazardEvent": {
            "type_id": "GeoHazardEvent",
            "required": {"region": "string", "severity": "integer", "source_tier": "string"},
            "defaults": {"source_tier": "official"},
        },
    }
    aliases = {"RawGovAlert->GeoHazardEvent": {"region": ["area_code"], "severity": ["sev"]}}
    nodes = [
        {"node_id": "n1", "title": "Normalize Hazard", "input_types": ["GeoHazardEvent"], "output_type": "OrgBrainCard", "cost": 5},
        {"node_id": "n2", "title": "Compile Briefing", "input_types": ["OrgBrainCard"], "output_type": "DailyBriefing", "cost": 7},
    ]

    solved = solver.solve(
        start_types=["RawGovAlert"],
        target_type="DailyBriefing",
        nodes=nodes,
        schemas=schemas,
        adapter_aliases=aliases,
        catalog_epoch="epoch-2026-12-27",
    )
    assert solved["solvable"] is True
    assert [s["node_id"] for s in solved["steps"]] == ["n1", "n2"]
    assert len(solved["adapters"]) == 1
    assert solved["adapters"][0]["witness_passed"] is True
    assert len(solved["route_digest"]) >= 16


def test_prompt_context_profiler_detects_jurisdiction_intent_and_preferences() -> None:
    prof = PromptContextProfiler.from_file(CTX_GRID)
    out = prof.profile_prompt(
        "monthly vendor invoice and recurring subscription audit in Austin with concise checklist and official docs"
    )
    assert out["intent_mode"] == "audit_or_optimize"
    assert "austin" in out["jurisdictions"]
    assert "prefer_concise_checklist" in out["prompt_preferences"]
    assert "prefer_primary_sources" in out["prompt_preferences"]
