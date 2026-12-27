"""
Zero-dependency Grok Bot / Virtual PC / Cloud Computer Bilateral Org Brain Kit.

Designed to run inside ephemeral cloud sandboxes (python3 -I, zero pip packages):
  1. Pulls live unmet gaps from public Intel (/wanted.json and /ask.json)
  2. Runs local MAP-Elites + diagnostic mutation + scenario deepening inside SQLite WAL
  3. Produces verified candidate Intel JSONL bits + canonical SHA-256 checkpoint receipts
     ready to sync back to a company's Org Brain or public Intel before the container sleeps.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from .canonical import content_sha256
from .grid_runtime import NodeGridRuntime
from .intel_emitter import IntelBitEmitter
from .multi_domain_lab import MultiDomainLabGrid
from .persistent_swarm import PersistentSwarmRuntime


class CloudPcSwarmKit:
    """Self-contained bilateral loop between a bot's ephemeral cloud PC and an Org Brain."""

    def __init__(
        self,
        swarm_grid: NodeGridRuntime,
        lab_grid: MultiDomainLabGrid,
        intel_base_url: str = "https://intel.teleionlabs.com",
    ) -> None:
        self.swarm_grid = swarm_grid
        self.lab_grid = lab_grid
        self.intel_base_url = intel_base_url.rstrip("/")

    def pull_live_wanted_gaps(self) -> List[Dict[str, Any]]:
        """Fetch live zero-bit or high-demand gaps from intel.teleionlabs.com/wanted.json."""
        limit = self.lab_grid.get("cloud_pc_wanted_pull_limit")
        timeout_s = self.lab_grid.get("cloud_pc_http_timeout_sec")
        req = urllib.request.Request(
            f"{self.intel_base_url}/wanted.json",
            headers={"User-Agent": "IdeaMutationSwarm-CloudPC/0.3"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
        raw = doc.get("wanted") or doc.get("items") or doc.get("gaps") or []
        # Prioritize zero-bit gaps first, then highest asked count
        ordered = sorted(raw, key=lambda x: (int(x.get("bits", 0)), -int(x.get("asked", 0))))
        return list(ordered[:limit])

    def run_ephemeral_cloud_pc_cycle(
        self,
        workspace_dir: Path,
        live_pull: bool = True,
        fallback_topics: List[str] | None = None,
    ) -> Dict[str, Any]:
        """
        Execute one complete, crash-safe Cloud-PC cycle:
          pull gaps -> convert to seeds -> run persistent WAL mutation -> export Intel JSONL + checkpoint receipt.
        """
        ws = Path(workspace_dir)
        ws.mkdir(parents=True, exist_ok=True)

        pulled_gaps: List[Dict[str, Any]] = []
        pull_mode = "fallback_offline"
        if live_pull:
            try:
                pulled_gaps = self.pull_live_wanted_gaps()
                pull_mode = "live_wanted_json"
            except Exception:
                pulled_gaps = []

        if not pulled_gaps:
            topics = fallback_topics or [
                "Resilient local-first agent state sync and crash recovery",
                "Zero-dependency semantic routing and micro-model verification harness",
            ]
            pulled_gaps = [{"id": f"offline-{i}", "topic": t, "bits": 0, "asked": 1} for i, t in enumerate(topics)]

        seeds: List[Dict[str, Any]] = []
        for idx, g in enumerate(pulled_gaps):
            topic_txt = str(g.get("topic") or f"Unmet gap {idx}")
            seeds.append({
                "node_id": f"cloudpc-gap-{g.get('id', idx)}",
                "title": f"Gap Solution Blueprint: {topic_txt}",
                "thesis": f"Verifiable, cost-bounded, primary-source architecture addressing live gap: {topic_txt}.",
                "depth_rung": 0,
                "controls": ["typed_io_contract", "bounded_queue"],
                "components": ["primary_source_verifier", "cloud_pc_cli_runner"],
                "verification_gates": ["live_http_and_schema_gate"],
                "evidence": [
                    {
                        "source_uri": f"{self.intel_base_url}/wanted.json#{g.get('id', idx)}",
                        "metric_key": "existing_bits",
                        "measured_value": str(g.get("bits", 0)),
                        "claim": f"Live gap prioritized with {g.get('bits', 0)} existing bits",
                    }
                ],
                "tags": ["cloud-pc", "wanted-gap", "bilateral-sync"],
            })

        db_path = ws / "cloud_pc_swarm.sqlite"
        out_jsonl = ws / "cloud_pc_elites.jsonl"
        receipt_path = ws / "cloud_pc_checkpoint_receipt.json"

        swarm = PersistentSwarmRuntime(db_path, self.swarm_grid)
        swarm.ingest_seeds(seeds)
        run_report = swarm.run_persistent_rounds(rounds=self.swarm_grid.get("mutation_rounds"))

        emitter = IntelBitEmitter(
            self.swarm_grid,
            source_link="https://github.com/Amarel-Taylor-Scott/idea-mutation-swarm-harness",
            by_tag="grokbot-cloud-pc-kit",
        )
        exported = emitter.export_jsonl(swarm.archive, out_jsonl, topic="cloud-pc-mutated-blueprints")
        prefix_len = int(self.swarm_grid.get("receipt_hash_prefix_len"))
        checkpoint_hash = content_sha256(
            {
                "pull_mode": pull_mode,
                "gaps_pulled": len(pulled_gaps),
                "exported_bits": exported,
                "archive": run_report["archive"],
            },
            prefix_len,
        )
        receipt = {
            "pull_mode": pull_mode,
            "gaps_pulled": len(pulled_gaps),
            "sample_gap_topics": [str(g.get("topic", "")) for g in pulled_gaps],
            "exported_bits": exported,
            "checkpoint_sha256": checkpoint_hash,
            "run_report": run_report,
            "elites_jsonl": str(out_jsonl),
        }
        receipt_path.write_text(json.dumps(receipt, indent=1), encoding="utf-8")
        return receipt
