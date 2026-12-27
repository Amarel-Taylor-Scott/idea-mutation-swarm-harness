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
from .tracer import diff_traces, load_trace_jsonl


DEFAULT_GRID = Path(__file__).resolve().parents[2] / "config" / "mutation_swarm_grid.json"
DEFAULT_LAB_GRID = Path(__file__).resolve().parents[2] / "config" / "evolution_lab_grid.json"
DEFAULT_MULTI_GRID = Path(__file__).resolve().parents[2] / "config" / "multi_domain_experiments_grid.json"
DEFAULT_PROTO_GRID = Path(__file__).resolve().parents[2] / "config" / "search_protocols_and_checklists_grid.json"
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
