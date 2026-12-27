"""Sparse 4-layer cascade factorization for 3.77M-cell demand lattices and beyond-10GB D1+R2+Vectorize sharding."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .canonical import content_sha256, normalize_token_set


class SparseLatticeCascadeEngine:
    """
    Losslessly factors a 6-axis combinatorial question lattice (e.g., 24 x 52 x 18 x 14 x 3 x 4 = 3,773,952 cells)
    into a compact 4-layer sparse override cascade:
      - Eliminates runtime-only axes (channels x confidence_bands) from storage completely.
      - Factors universal epistemic probes (14) and universal slot playbooks (18) into Layer 0.
      - Stores Archetype x Slot norms in Layer 1 (24 x 18 = 432).
      - Stores Jurisdiction overrides ONLY for truly jurisdiction-varying slots in Layer 2 (52 x 6 = 312).
      - Stores sparse (Archetype, Jurisdiction, Slot) intersection deltas ONLY where verified local rules diverge,
        plus lazy cache-on-miss demand escalation when cascade confidence < usable_floor.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.params: Dict[str, int] = {}
        for key, axis in (self.spec.get("parameters") or {}).items():
            val = int(axis["active"])
            self.params[key] = max(int(axis["low"]), min(int(axis["high"]), val))
        self.jurisdiction_varying_slots = set(self.spec.get("jurisdiction_varying_slots") or [])
        self.layer0_slots: Dict[str, Dict[str, Any]] = {}
        self.layer0_probes: Dict[str, Dict[str, Any]] = {}
        self.layer1_archetype_slot: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.layer2_jurisdiction_slot: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.layer2b_intersections: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    @classmethod
    def from_file(cls, path: Path) -> "SparseLatticeCascadeEngine":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get_param(self, key: str) -> int:
        return int(self.params[key])

    def put_universal_slot(self, slot: str, record: Dict[str, Any]) -> None:
        self.layer0_slots[slot] = dict(record)

    def put_universal_probe(self, probe: str, record: Dict[str, Any]) -> None:
        self.layer0_probes[probe] = dict(record)

    def put_archetype_slot(self, archetype: str, slot: str, record: Dict[str, Any]) -> None:
        self.layer1_archetype_slot[(archetype, slot)] = dict(record)

    def put_jurisdiction_slot(self, jurisdiction: str, slot: str, record: Dict[str, Any]) -> None:
        self.layer2_jurisdiction_slot[(jurisdiction, slot)] = dict(record)

    def put_intersection_delta(self, archetype: str, jurisdiction: str, slot: str, record: Dict[str, Any]) -> None:
        self.layer2b_intersections[(archetype, jurisdiction, slot)] = dict(record)

    def resolve_cell(
        self,
        archetype: str,
        jurisdiction: str,
        slot: str,
        probe: str,
        channel: str = "background_agent",
        confidence_band: str = "runtime_dynamic",
        tenant_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Resolve any of the 3.77M lattice coordinates through the 4-layer sparse override cascade."""
        merged: Dict[str, Any] = {}
        layers_applied: List[str] = []
        conf = 0

        if slot in self.layer0_slots:
            merged.update(self.layer0_slots[slot])
            layers_applied.append(f"L0:slot:{slot}")
            conf += self.get_param("layer_base_confidence")
        if probe in self.layer0_probes:
            merged["epistemic_probe"] = self.layer0_probes[probe]
            layers_applied.append(f"L0:probe:{probe}")
        if (archetype, slot) in self.layer1_archetype_slot:
            merged.update(self.layer1_archetype_slot[(archetype, slot)])
            layers_applied.append(f"L1:archetype:{archetype}:{slot}")
            conf += self.get_param("layer_archetype_boost")
        needs_jurisdiction = slot in self.jurisdiction_varying_slots
        if (jurisdiction, slot) in self.layer2_jurisdiction_slot:
            merged.update(self.layer2_jurisdiction_slot[(jurisdiction, slot)])
            layers_applied.append(f"L2:jurisdiction:{jurisdiction}:{slot}")
            conf += self.get_param("layer_jurisdiction_boost")
        elif not needs_jurisdiction and (archetype, slot) in self.layer1_archetype_slot:
            # Slot does not vary by jurisdiction; archetype layer already provides full regional coverage
            conf += self.get_param("layer_jurisdiction_boost")
        if (archetype, jurisdiction, slot) in self.layer2b_intersections:
            merged.update(self.layer2b_intersections[(archetype, jurisdiction, slot)])
            layers_applied.append(f"L2b:delta:{archetype}:{jurisdiction}:{slot}")
            conf += self.get_param("layer_intersection_boost")
        if tenant_override:
            merged.update(tenant_override)
            layers_applied.append("L3:tenant_private_override")
            conf += self.get_param("layer_tenant_override_boost")

        conf_clamped = max(0, min(self.get_param("score_scale_max"), conf))
        usable_floor = self.get_param("usable_floor")
        needs_materialization = conf_clamped < usable_floor
        cell_key = content_sha256(
            {"a": archetype, "j": jurisdiction, "s": slot, "p": probe},
            self.get_param("hash_prefix_len"),
        )
        return {
            "cell_key": cell_key,
            "coordinates": {
                "archetype": archetype,
                "jurisdiction": jurisdiction,
                "slot": slot,
                "probe": probe,
                "runtime_channel": channel,
                "runtime_confidence_band": confidence_band,
            },
            "jurisdiction_sensitive_slot": needs_jurisdiction,
            "layers_applied": layers_applied,
            "resolved_confidence": conf_clamped,
            "materialize_delta_needed": needs_materialization,
            "resolved_payload": merged,
        }

    def compression_report(self) -> Dict[str, Any]:
        """Quantify lossless algebraic factorization of the 6-axis demand lattice."""
        a = self.get_param("archetype_count")
        j = self.get_param("jurisdiction_count")
        s = self.get_param("total_slot_count")
        s_j = self.get_param("jurisdiction_varying_slot_count")
        p = self.get_param("epistemic_probe_count")
        ch = self.get_param("runtime_channel_count")
        bd = self.get_param("runtime_confidence_band_count")
        deltas = self.get_param("sparse_intersection_delta_budget")

        raw_cells = a * j * s * p * ch * bd
        after_runtime_strip = a * j * s * p
        after_probe_factor = a * j * s
        canonical_core_bits = s + p + (a * s) + (j * s_j)
        total_factored_bits = canonical_core_bits + deltas

        raw_b = self.get_param("measured_prod_raw_bytes_per_bit")
        slim_b = self.get_param("slim_d1_index_bytes_per_bit")
        mb = float(self.get_param("bytes_per_mb"))
        gb = float(self.get_param("mb_per_gb"))
        digits = self.get_param("round_digits")

        return {
            "raw_cartesian_cells": raw_cells,
            "after_runtime_axes_stripped": after_runtime_strip,
            "after_universal_probes_factored": after_probe_factor,
            "canonical_core_bits": canonical_core_bits,
            "sparse_intersection_delta_budget": deltas,
            "total_factored_bits": total_factored_bits,
            "compression_ratio_x": round(float(raw_cells) / float(max(1, total_factored_bits)), digits),
            "raw_naive_d1_gb": round((float(raw_cells) * float(raw_b)) / (mb * gb), digits),
            "factored_full_d1_mb": round((float(total_factored_bits) * float(raw_b)) / mb, digits),
            "factored_hot_index_d1_mb": round((float(total_factored_bits) * float(slim_b)) / mb, digits),
        }


class BeyondTenGbShardedRouter:
    """
    Horizontal sharding & Hot-D1 / Cold-R2 storage splitter engineered to scale past Cloudflare D1's
    10 GB single-database limit cleanly to 1M, 10M, and 50M+ bits.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.params: Dict[str, int] = {}
        for key, axis in (self.spec.get("parameters") or {}).items():
            val = int(axis["active"])
            self.params[key] = max(int(axis["low"]), min(int(axis["high"]), val))
        self.shards: List[Dict[str, Any]] = list(self.spec.get("d1_shards") or [])
        self.hot_fields = set(self.spec.get("hot_d1_fields") or [])
        self.cold_fields = set(self.spec.get("cold_r2_fields") or [])

    @classmethod
    def from_file(cls, path: Path) -> "BeyondTenGbShardedRouter":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get_param(self, key: str) -> int:
        return int(self.params[key])

    def route_bit_shard(self, bit: Dict[str, Any]) -> Dict[str, Any]:
        """Assign a bit deterministically to its domain-partitioned D1 shard + Vectorize index."""
        text_sig = f"{bit.get('topic', '')} {bit.get('kind', '')} {' '.join(bit.get('labels') or [])}"
        tokens = normalize_token_set(text_sig)
        best_shard = None
        best_overlap = 0
        for sh in self.shards:
            sh_tokens = normalize_token_set(" ".join(sh.get("topics") or []))
            ov = len(tokens & sh_tokens)
            if ov > best_overlap:
                best_overlap = ov
                best_shard = sh
        if best_shard is None:
            # Deterministic consistent-hash fallback across shards
            bid = str(bit.get("id") or bit.get("title") or "")
            digest = hashlib.sha256(bid.encode("utf-8")).digest()
            idx = digest[0] % max(1, len(self.shards))
            best_shard = self.shards[idx]
        return {
            "shard_id": best_shard["shard_id"],
            "d1_binding": best_shard["binding"],
            "vector_index": best_shard["vector_index"],
            "topic_overlap": best_overlap,
        }

    def route_query_shards(self, query: str) -> List[Dict[str, Any]]:
        """Select top candidate D1 shards for bounded fan-out search (avoids scattering across all shards)."""
        q_tokens = normalize_token_set(query)
        scored: List[Tuple[int, str, Dict[str, Any]]] = []
        for sh in self.shards:
            sh_tokens = normalize_token_set(" ".join(sh.get("topics") or []) + " " + str(sh["shard_id"]))
            ov = len(q_tokens & sh_tokens)
            scored.append((ov, str(sh["shard_id"]), sh))
        scored.sort(key=lambda x: (-x[0], x[1]))
        top_n = self.get_param("fanout_max_shards_open_query")
        matched = [sh for ov, _, sh in scored if ov > 0][:top_n]
        if not matched:
            matched = [sh for _, _, sh in scored[:top_n]]
        return [
            {"shard_id": sh["shard_id"], "d1_binding": sh["binding"], "vector_index": sh["vector_index"]}
            for sh in matched
        ]

    def split_hot_cold(self, bit: Dict[str, Any]) -> Dict[str, Any]:
        """
        Split a rich bit into:
          1. Slim Hot D1 Index Row (FTS5 + ranking + routing metadata + r2_body_sha256 pointer).
          2. Immutable Content-Addressed Cold R2 Object (full body text, code examples, attributes, edges).
        Measures exact D1 byte savings on the serialized payloads.
        """
        cold_payload = {k: v for k, v in bit.items() if k in self.cold_fields and v is not None}
        body_sha = content_sha256(cold_payload, self.get_param("hash_prefix_len"))
        r2_key = f"cas/bits/{body_sha}.json"

        hot_row = {k: v for k, v in bit.items() if k in self.hot_fields}
        if not hot_row.get("short") and bit.get("text"):
            hot_row["short"] = str(bit["text"])[: self.get_param("short_preview_chars")]
        hot_row["r2_body_sha256"] = body_sha
        hot_row["r2_key"] = r2_key

        full_bytes = len(json.dumps(bit, ensure_ascii=False).encode("utf-8"))
        hot_bytes = len(json.dumps(hot_row, ensure_ascii=False).encode("utf-8"))
        cold_bytes = len(json.dumps(cold_payload, ensure_ascii=False).encode("utf-8"))
        digits = self.get_param("round_digits")
        return {
            "shard": self.route_bit_shard(bit),
            "hot_d1_row": hot_row,
            "cold_r2_key": r2_key,
            "cold_r2_payload": cold_payload,
            "full_json_bytes": full_bytes,
            "hot_d1_bytes": hot_bytes,
            "cold_r2_bytes": cold_bytes,
            "d1_reduction_ratio_x": round(float(full_bytes) / float(max(1, hot_bytes)), digits),
        }

    def project_scale_tiers(self, target_bit_counts: List[int]) -> List[Dict[str, Any]]:
        """
        Compare Single-D1 Raw (at live measured 8,924 B/bit) against Hot-D1/Cold-R2 Split + Sharded D1 +
        Multi-Vectorize across 1M, 3.77M, 10M, and 50M bit tiers.
        """
        raw_b = float(self.get_param("measured_prod_raw_bytes_per_bit"))
        slim_b = float(self.get_param("slim_d1_index_bytes_per_bit"))
        r2_body_b = max(0.0, raw_b - slim_b)
        mb = float(self.get_param("bytes_per_mb"))
        gb = float(self.get_param("mb_per_gb"))
        d1_hard_gb = float(self.get_param("d1_hard_limit_mb")) / gb
        d1_safe_gb = d1_hard_gb * (float(self.get_param("d1_safe_utilization_pct")) / float(self.get_param("score_scale_max")))
        vec_safe = float(self.get_param("vectorize_max_vectors_per_index")) * (
            float(self.get_param("vectorize_safe_utilization_pct")) / float(self.get_param("score_scale_max"))
        )
        d1_inc_gb = float(self.get_param("d1_included_storage_gb"))
        d1_over_usd = float(self.get_param("d1_overage_cents_per_gb_mo")) / float(self.get_param("cents_per_dollar"))
        r2_usd_per_gb = (
            float(self.get_param("r2_cents_per_10gb_mo"))
            / float(self.get_param("cents_per_dollar"))
            / float(self.get_param("ten_gb_unit"))
        )
        digits = self.get_param("round_digits")

        rows: List[Dict[str, Any]] = []
        for count in target_bit_counts:
            n = int(count)
            naive_gb = (float(n) * raw_b) / (mb * gb)
            hot_d1_gb = (float(n) * slim_b) / (mb * gb)
            cold_r2_gb = (float(n) * r2_body_b) / (mb * gb)

            shards_without_r2_split = max(1, int(math.ceil(naive_gb / max(1.0, d1_safe_gb))))
            shards_with_r2_split = max(1, int(math.ceil(hot_d1_gb / max(1.0, d1_safe_gb))))
            vec_indexes = max(1, int(math.ceil(float(n) / max(1.0, vec_safe))))

            d1_monthly_usd = max(0.0, hot_d1_gb - d1_inc_gb) * d1_over_usd
            r2_monthly_usd = cold_r2_gb * r2_usd_per_gb
            rows.append(
                {
                    "bit_count": n,
                    "naive_single_d1_gb": round(naive_gb, digits),
                    "exceeds_single_10gb_d1": naive_gb > d1_hard_gb,
                    "shards_needed_without_r2_split": shards_without_r2_split,
                    "hot_d1_total_gb_with_r2_split": round(hot_d1_gb, digits),
                    "cold_r2_total_gb": round(cold_r2_gb, digits),
                    "shards_needed_with_r2_split": shards_with_r2_split,
                    "vectorize_indexes_needed": vec_indexes,
                    "est_monthly_storage_usd_d1_plus_r2": round(d1_monthly_usd + r2_monthly_usd, digits),
                }
            )
        return rows
