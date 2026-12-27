"""Command-line interface for idea-mutation-swarm-harness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from .grid_runtime import NodeGridRuntime
from .intel_emitter import IntelBitEmitter
from .persistent_swarm import PersistentSwarmRuntime
from .evolution_lab import EvolutionLabGrid, SpatialEvolutionExperiment
from .multi_domain_lab import MultiDomainLabGrid, run_all_multi_domain_experiments
from .cloud_pc_kit import CloudPcSwarmKit
from .protocol_index import ProtocolIndex
from .tracer import TraceRecorder, diff_traces, load_trace_jsonl
from .bit_mutator_harness import BitMutatorHarness
from .user_retrieval import UserRetrievalProfile, UserScopedRetrievalEngine
from .research_routine_harness import DemandLatticeGapHarvester, ScaleArchitecturePlanner, SiteIndexBandit
from .sparse_cascade_and_sharding import BeyondTenGbShardedRouter, SparseLatticeCascadeEngine
from .federated_storage import FederatedStorageRouter
from .autoscaler import AimdSwarmWorkerAutoscaler, WarmPoolShardAutoscaler
from .spatial_harvester import SpatialScopeHarvester
from .north_star_adapters import DeterministicQueryDecomposer
from .usefulness_benchmark import IntelUsefulnessABHarness


DEFAULT_GRID = Path(__file__).resolve().parents[2] / "config" / "mutation_swarm_grid.json"
DEFAULT_LAB_GRID = Path(__file__).resolve().parents[2] / "config" / "evolution_lab_grid.json"
DEFAULT_MULTI_GRID = Path(__file__).resolve().parents[2] / "config" / "multi_domain_experiments_grid.json"
DEFAULT_PROTO_GRID = Path(__file__).resolve().parents[2] / "config" / "search_protocols_and_checklists_grid.json"
DEFAULT_SCALE_GRID = Path(__file__).resolve().parents[2] / "config" / "scale_1m_and_site_index_grid.json"
DEFAULT_SHARD_GRID = Path(__file__).resolve().parents[2] / "config" / "sparse_cascade_and_sharding_grid.json"
DEFAULT_FED_GRID = Path(__file__).resolve().parents[2] / "config" / "federated_storage_and_taedri_grid.json"
DEFAULT_AUTO_GRID = Path(__file__).resolve().parents[2] / "config" / "autoscaler_grid.json"
DEFAULT_SPATIAL_GRID = Path(__file__).resolve().parents[2] / "config" / "spatial_intelligence_grid.json"
DEFAULT_AB_GRID = Path(__file__).resolve().parents[2] / "config" / "quality_and_ab_benchmark_grid.json"
DEFAULT_SEEDS = Path(__file__).resolve().parents[2] / "examples" / "seed_ideas.json"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Grid-governed MAP-Elites idea mutation and persistent swarm harness.")
    ap.add_argument("--grid", type=Path, default=DEFAULT_GRID, help="Path to NodeGrid JSON specification.")
    ap.add_argument("--db", type=Path, default=Path("swarm_state.sqlite"), help="Path to SQLite WAL swarm state database.")
    sub = ap.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Ingest seed ideas and execute persistent mutation rounds.")
    p_run.add_argument("--seeds", type=Path, required=True, help="JSON list of seed ideas.")
    p_run.add_argument("--rounds", type=int, default=None, help="Override mutation rounds within NodeGrid bounds.")
    p_run.add_argument("--export-intel", type=Path, default=None, help="Optional output JSONL path for Org Brain bits.")
    p_run.add_argument("--source-link", type=str, default="https://intel.teleionlabs.com/own", help="Source link for emitted bits.")
    p_run.add_argument("--topic", type=str, default="mutated-system-designs", help="Topic slug for emitted bits.")

    sub.add_parser("recover", help="Reclaim stale crashed worker leases from SQLite WAL.")
    sub.add_parser("status", help="Inspect current persistent swarm queue and MAP-Elites archive coverage.")

    p_exp = sub.add_parser("expand-grid", help="Auto-expand saturated NodeGrid boundaries into next generation.")
    p_exp.add_argument("--axes", nargs="*", default=[], help="Observed saturated parameter axis names.")
    p_exp.add_argument("--out", type=Path, default=None, help="Optional file path to write next-generation grid.")

    p_ab = sub.add_parser("ablate", help="Run controlled multi-seed evolutionary paradigm ablation lab.")
    p_ab.add_argument("--lab-grid", type=Path, default=DEFAULT_LAB_GRID, help="Path to evolution_lab_grid.json.")
    p_ab.add_argument("--out", type=Path, default=None, help="Optional JSON receipt output path.")

    p_ma = sub.add_parser("multi-ablate", help="Run 3-domain evolutionary benchmark + 20-worker WAL chaos stress test.")
    p_ma.add_argument("--multi-grid", type=Path, default=DEFAULT_MULTI_GRID, help="Path to multi_domain_experiments_grid.json.")
    p_ma.add_argument("--lab-grid", type=Path, default=DEFAULT_LAB_GRID, help="Path to evolution_lab_grid.json.")
    p_ma.add_argument("--seeds", type=Path, default=DEFAULT_SEEDS, help="Path to seed ideas JSON.")
    p_ma.add_argument("--out", type=Path, default=None, help="Optional JSON receipt output path.")

    p_cp = sub.add_parser("cloud-pc", help="Run zero-dependency Grok Bot / Cloud-PC bilateral Org Brain cycle.")
    p_cp.add_argument("--multi-grid", type=Path, default=DEFAULT_MULTI_GRID, help="Path to multi_domain_experiments_grid.json.")
    p_cp.add_argument("--workspace", type=Path, default=Path("/tmp/grokbot_cloud_pc_ws"), help="Ephemeral cloud PC workspace.")
    p_cp.add_argument("--offline", action="store_true", help="Use offline fallback topics instead of live /wanted.json.")

    p_pr = sub.add_parser("protocols", help="Search the agent search-protocol, meta-harness, and verification checklist index.")
    p_pr.add_argument("--proto-grid", type=Path, default=DEFAULT_PROTO_GRID, help="Path to search_protocols_and_checklists_grid.json.")
    p_pr.add_argument("--query", type=str, default="", help="Optional search query over protocols, harnesses, and checklists.")

    p_td = sub.add_parser("trace-diff", help="Compare two JSONL execution traces deterministically.")
    p_td.add_argument("--baseline", type=Path, required=True, help="Baseline trace JSONL.")
    p_td.add_argument("--candidate", type=Path, required=True, help="Candidate trace JSONL.")

    p_mb = sub.add_parser("mutate-bits", help="Diagnose and enrich thin knowledge bits into POST /bits/add patches.")
    p_mb.add_argument("--scale-grid", type=Path, default=DEFAULT_SCALE_GRID, help="Path to scale_1m_and_site_index_grid.json.")
    p_mb.add_argument("--input", type=Path, required=True, help="Input JSON or JSONL file of knowledge bits.")
    p_mb.add_argument("--out", type=Path, default=None, help="Optional output JSON report path.")

    p_sp = sub.add_parser("scale-plan", help="Compute sharded D1/Vectorize capacity plan, Site Index yields, and lattice probe batch.")
    p_sp.add_argument("--scale-grid", type=Path, default=DEFAULT_SCALE_GRID, help="Path to scale_1m_and_site_index_grid.json.")
    p_sp.add_argument("--target-bits", type=int, default=None, help="Override target public bit count.")
    p_sp.add_argument("--probe-seed", type=int, default=0, help="Deterministic seed for demand-lattice sampling.")

    p_us = sub.add_parser("user-search", help="Run trust-zone isolated, profile-aware 5-axis search with federated fallback.")
    p_us.add_argument("--scale-grid", type=Path, default=DEFAULT_SCALE_GRID, help="Path to scale_1m_and_site_index_grid.json.")
    p_us.add_argument("--corpus", type=Path, required=True, help="JSON or JSONL corpus of bits.")
    p_us.add_argument("--query", type=str, required=True, help="Search query string.")
    p_us.add_argument("--tenant", type=str, default="public", help="Tenant ID for scoped access.")
    p_us.add_argument("--client", type=str, default=None, help="Optional client namespace ID.")
    p_us.add_argument("--zones", nargs="+", default=["public_intel"], help="Allowed trust zones.")
    p_us.add_argument("--domains", nargs="*", default=[], help="Active user domain context tags.")

    p_cp2 = sub.add_parser("cascade-plan", help="Compute 3.77M sparse lattice compression and beyond-10GB D1+R2 sharding projections.")
    p_cp2.add_argument("--shard-grid", type=Path, default=DEFAULT_SHARD_GRID, help="Path to sparse_cascade_and_sharding_grid.json.")
    p_cp2.add_argument("--targets", nargs="+", type=int, default=[1000000, 3773952, 10000000, 50000000], help="Bit count milestones to project.")

    p_sr = sub.add_parser("shard-route", help="Route a query to bounded D1 shards and Vectorize indexes.")
    p_sr.add_argument("--shard-grid", type=Path, default=DEFAULT_SHARD_GRID, help="Path to sparse_cascade_and_sharding_grid.json.")
    p_sr.add_argument("--query", type=str, required=True, help="Query string to route.")

    p_st = sub.add_parser("storage-route", help="Plan content-addressed multi-mirror placement across R2, GitHub, HuggingFace, S3, and Cold Vault.")
    p_st.add_argument("--fed-grid", type=Path, default=DEFAULT_FED_GRID, help="Path to federated_storage_and_taedri_grid.json.")
    p_st.add_argument("--artifact-id", type=str, required=True, help="Artifact identifier.")
    p_st.add_argument("--visibility", choices=["public", "private"], default="public", help="Trust-zone visibility.")
    p_st.add_argument("--format", type=str, default="jsonl", help="Artifact format (jsonl, parquet, sqlite, blob).")
    p_st.add_argument("--size-mb", type=float, default=1.0, help="Estimated artifact size in MiB.")
    p_st.add_argument("--rpm", type=int, default=100, help="Expected requests per minute.")

    p_as = sub.add_parser("autoscale-sim", help="Simulate zero-downtime D1/Vectorize warm-pool shard rotation and AIMD worker backpressure.")
    p_as.add_argument("--auto-grid", type=Path, default=DEFAULT_AUTO_GRID, help="Path to autoscaler_grid.json.")
    p_as.add_argument("--total-bits", type=int, default=15000000, help="Total public bits to simulate ingesting.")

    p_sh = sub.add_parser("harvest-geo", help="Harvest live public regional weather, fire, disaster, seismic, and municipal permit streams.")
    p_sh.add_argument("--spatial-grid", type=Path, default=DEFAULT_SPATIAL_GRID, help="Path to spatial_intelligence_grid.json.")
    p_sh.add_argument("--out", type=Path, default=None, help="Optional output JSONL path.")

    p_dq = sub.add_parser("decompose-query", help="Decompose a compound question into sub-queries using TAEDRI DeterministicQueryDecomposer.")
    p_dq.add_argument("--spatial-grid", type=Path, default=DEFAULT_SPATIAL_GRID, help="Path to spatial_intelligence_grid.json.")
    p_dq.add_argument("--query", type=str, required=True, help="Compound query string.")

    p_ab2 = sub.add_parser("ab-bench", help="Run paired With-Intel vs Without-Intel A/B usefulness benchmark across live endpoints.")
    p_ab2.add_argument("--ab-grid", type=Path, default=DEFAULT_AB_GRID, help="Path to quality_and_ab_benchmark_grid.json.")
    p_ab2.add_argument("--base-url", type=str, default="https://intel.teleionlabs.com", help="Live Org Brain base URL.")
    p_ab2.add_argument("--out", type=Path, default=None, help="Optional JSON receipt output path.")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    grid = NodeGridRuntime.from_file(args.grid)

    if args.command == "multi-ablate":
        report = run_all_multi_domain_experiments(
            multi_grid_path=args.multi_grid,
            spatial_grid_path=args.lab_grid,
            swarm_grid_path=args.grid,
            seeds_path=args.seeds,
            chaos_db_path=args.db,
        )
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "protocols":
        pidx = ProtocolIndex.from_file(args.proto_grid)
        print(json.dumps(pidx.search(args.query), indent=2))
        return 0

    if args.command == "trace-diff":
        rep = diff_traces(load_trace_jsonl(args.baseline), load_trace_jsonl(args.candidate))
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "mutate-bits":
        raw_txt = args.input.read_text(encoding="utf-8").strip()
        bits = json.loads(raw_txt) if raw_txt.startswith("[") else [json.loads(ln) for ln in raw_txt.splitlines() if ln.strip()]
        harness = BitMutatorHarness.from_file(args.scale_grid)
        rep = harness.batch_mutate(bits)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "scale-plan":
        planner = ScaleArchitecturePlanner.from_file(args.scale_grid)
        harvester = DemandLatticeGapHarvester.from_file(args.scale_grid)
        bandit = SiteIndexBandit.from_file(args.scale_grid)
        payload = {
            "scale_plan": planner.build_plan(target_bits=args.target_bits),
            "demand_lattice_capacity": harvester.total_lattice_cells(),
            "sample_probes": harvester.sample_stratified_probes(seed=args.probe_seed)[:5],
            "top_site_sources": bandit.select_next_sources(count=5),
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "user-search":
        raw_txt = args.corpus.read_text(encoding="utf-8").strip()
        corpus = json.loads(raw_txt) if raw_txt.startswith("[") else [json.loads(ln) for ln in raw_txt.splitlines() if ln.strip()]
        engine = UserScopedRetrievalEngine.from_file(args.scale_grid)
        prof = UserRetrievalProfile(
            profile_id=f"cli-{args.tenant}",
            tenant_id=args.tenant,
            client_id=args.client,
            allowed_zones=list(args.zones),
            active_domains=list(args.domains),
        )
        res = engine.search(args.query, corpus, prof)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "cascade-plan":
        casc = SparseLatticeCascadeEngine.from_file(args.shard_grid)
        router = BeyondTenGbShardedRouter.from_file(args.shard_grid)
        print(json.dumps({
            "lattice_compression": casc.compression_report(),
            "beyond_10gb_projections": router.project_scale_tiers(args.targets),
        }, indent=2))
        return 0

    if args.command == "shard-route":
        router = BeyondTenGbShardedRouter.from_file(args.shard_grid)
        print(json.dumps({"query": args.query, "target_shards": router.route_query_shards(args.query)}, indent=2))
        return 0

    if args.command == "storage-route":
        frouter = FederatedStorageRouter.from_file(args.fed_grid)
        fake_bytes = b"0" * max(1, int(args.size_mb * 1048576))
        manifest = frouter.plan_placement(
            artifact_id=args.artifact_id,
            payload_bytes=fake_bytes,
            visibility=args.visibility,
            artifact_format=args.format,
            expected_rpm=args.rpm,
        )
        print(json.dumps(manifest.to_dict(), indent=2))
        return 0

    if args.command == "autoscale-sim":
        s_auto = WarmPoolShardAutoscaler.from_file(args.auto_grid)
        w_auto = AimdSwarmWorkerAutoscaler.from_file(args.auto_grid)
        step_size = max(1, args.total_bits // 20)
        rem = args.total_bits
        while rem > 0:
            take = min(rem, step_size)
            s_auto.ingest_public_batch(take)
            rem -= take
        aimd_trace = [
            w_auto.step(queue_depth=1500, p95_latency_ms=300, error_rate_pct=0.0, daily_spend_cents=50),
            w_auto.step(queue_depth=2500, p95_latency_ms=350, error_rate_pct=0.0, daily_spend_cents=150),
            w_auto.step(queue_depth=2500, p95_latency_ms=2100, error_rate_pct=6.0, daily_spend_cents=150),
            w_auto.step(queue_depth=4000, p95_latency_ms=280, error_rate_pct=0.0, daily_spend_cents=3000),
        ]
        print(json.dumps({"storage_autoscale": s_auto.summary(), "aimd_trace": aimd_trace}, indent=2))
        return 0

    if args.command == "harvest-geo":
        harv = SpatialScopeHarvester.from_file(args.spatial_grid)
        res = harv.harvest_live()
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text("\n".join(json.dumps(b, ensure_ascii=False) for b in res["bits"]) + "\n", encoding="utf-8")
        print(json.dumps({"total_bits": res["total_bits"], "streams": res["streams"]}, indent=2))
        return 0

    if args.command == "decompose-query":
        dec = DeterministicQueryDecomposer(json.loads(args.spatial_grid.read_text(encoding="utf-8")))
        print(json.dumps({"query": args.query, "subqueries": dec.decompose(args.query)}, indent=2))
        return 0

    if args.command == "ab-bench":
        harness = IntelUsefulnessABHarness.from_file(args.ab_grid)
        rep = harness.run_live_suite(base_url=args.base_url)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "cloud-pc":
        mgrid = MultiDomainLabGrid.from_file(args.multi_grid)
        kit = CloudPcSwarmKit(grid, mgrid)
        receipt = kit.run_ephemeral_cloud_pc_cycle(args.workspace, live_pull=not args.offline)
        print(json.dumps(receipt, indent=2))
        return 0

    if args.command == "ablate":
        lab_grid = EvolutionLabGrid.from_file(args.lab_grid)
        exp = SpatialEvolutionExperiment(lab_grid)
        report = exp.run_ablation_suite()
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "expand-grid":
        next_grid, expanded = grid.auto_expand_boundaries(args.axes)
        payload = {
            "previous_generation": grid.generation,
            "next_generation": next_grid.generation,
            "expanded_axes": expanded,
            "ledger_state": next_grid.ledger.state,
            "cell_fingerprint": next_grid.cell_fingerprint(),
        }
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(next_grid.spec, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0

    swarm = PersistentSwarmRuntime(args.db, grid)
    if args.command == "recover":
        print(json.dumps(swarm.recover_stale_leases(), indent=2))
        return 0
    if args.command == "status":
        print(json.dumps({"archive": swarm.archive.coverage_summary(), "queue": swarm.queue_status()}, indent=2))
        return 0
    if args.command == "run":
        seeds = json.loads(args.seeds.read_text(encoding="utf-8"))
        swarm.ingest_seeds(seeds)
        report = swarm.run_persistent_rounds(rounds=args.rounds)
        if args.export_intel:
            emitter = IntelBitEmitter(grid, source_link=args.source_link)
            report["exported_intel_bits"] = emitter.export_jsonl(swarm.archive, args.export_intel, topic=args.topic)
        print(json.dumps(report, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
