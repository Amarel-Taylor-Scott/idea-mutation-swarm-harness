"""Continuous UCB1 site-index research selector, multi-axis demand-lattice gap prober, and 1M+ sharded capacity planner."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .canonical import content_sha256


class SiteIndexBandit:
    """
    UCB1 adaptive research-source selector over the declarative Multi-Tier Site Index.
    Rewards sources that yield high-value verified bits per request and penalizes WAF/403/429 blocks
    so continuous research routines focus compute on the highest-yield open lakes and forges.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.params: Dict[str, int] = {}
        for key, axis in (self.spec.get("parameters") or {}).items():
            val = int(axis["active"])
            self.params[key] = max(int(axis["low"]), min(int(axis["high"]), val))
        self.sources: Dict[str, Dict[str, Any]] = {
            str(s["source_id"]): dict(s) for s in (self.spec.get("site_index") or [])
        }
        self.stats: Dict[str, Dict[str, int]] = {
            sid: {"pulls": 0, "accepted": 0, "blocked": 0} for sid in self.sources
        }

    @classmethod
    def from_file(cls, path: Path) -> "SiteIndexBandit":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get_param(self, key: str) -> int:
        return int(self.params[key])

    def record_outcome(self, source_id: str, accepted_bits: int, blocked_requests: int = 0) -> None:
        st = self.stats[source_id]
        st["pulls"] += 1
        st["accepted"] += max(0, int(accepted_bits))
        st["blocked"] += max(0, int(blocked_requests))

    def select_next_sources(self, count: Optional[int] = None) -> List[Dict[str, Any]]:
        """Pick top-N sources using UCB1 score over verified yield ratio (accepted / (accepted + blocked + 1))."""
        limit = int(count if count is not None else self.get_param("fallback_site_limit"))
        total_pulls = max(1, sum(st["pulls"] for st in self.stats.values()))
        c_val = float(self.get_param("ucb_exploration_pct")) / float(self.get_param("score_scale_max"))
        ranked: List[Tuple[float, str]] = []
        for sid, st in self.stats.items():
            pulls = st["pulls"]
            if pulls == 0:
                score = float(self.get_param("score_scale_max")) + float(self.sources[sid].get("estimated_yield_bits", 0)) / float(self.get_param("target_public_bits"))
            else:
                denom = float(st["accepted"] + st["blocked"] + 1)
                mean_reward = float(st["accepted"]) / denom
                explore = c_val * math.sqrt(math.log(float(total_pulls + 1)) / float(pulls))
                score = mean_reward + explore
            ranked.append((score, sid))
        ranked.sort(key=lambda x: (-x[0], x[1]))
        return [
            {
                "source_id": sid,
                "name": self.sources[sid]["name"],
                "tier": self.sources[sid]["tier"],
                "ucb_score": round(sc, self.get_param("quarter_divisor")),
                "stats": dict(self.stats[sid]),
                "estimated_yield_bits": int(self.sources[sid].get("estimated_yield_bits", 0)),
            }
            for sc, sid in ranked[:limit]
        ]


class DemandLatticeGapHarvester:
    """
    Samples stratified queries across the combinatorial 6-axis demand lattice (e.g., 3,773,952 cells)
    WITHOUT materializing millions of redundant rows, evaluates coverage scores, and outputs prioritized
    research missions for weak or missing cells.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.params: Dict[str, int] = {}
        for key, axis in (self.spec.get("parameters") or {}).items():
            val = int(axis["active"])
            self.params[key] = max(int(axis["low"]), min(int(axis["high"]), val))
        self.axes: Dict[str, Any] = dict(self.spec.get("demand_lattice_axes") or {})

    @classmethod
    def from_file(cls, path: Path) -> "DemandLatticeGapHarvester":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get_param(self, key: str) -> int:
        return int(self.params[key])

    def total_lattice_cells(self) -> int:
        archetypes = len(self.axes.get("entity_archetypes") or [])
        jurisdictions = int(self.axes.get("jurisdiction_count", 1))
        slots = len(self.axes.get("operational_slots") or [])
        probes = len(self.axes.get("probe_types") or [])
        channels = int(self.axes.get("channel_count", 1))
        bands = int(self.axes.get("confidence_band_count", 1))
        return archetypes * jurisdictions * slots * probes * channels * bands

    def sample_stratified_probes(self, seed: int = 0, batch_size: Optional[int] = None) -> List[Dict[str, Any]]:
        """Deterministically sample diverse (archetype, jurisdiction, slot, probe_type) demand probes."""
        n = int(batch_size if batch_size is not None else self.get_param("probe_sample_batch_size"))
        archetypes = list(self.axes.get("entity_archetypes") or [])
        jurisdictions = list(self.axes.get("sample_jurisdictions") or [])
        slots = list(self.axes.get("operational_slots") or [])
        probes = list(self.axes.get("probe_types") or [])
        prefix_len = self.get_param("hash_prefix_len")
        out: List[Dict[str, Any]] = []
        for idx in range(n):
            a = archetypes[(seed + idx) % len(archetypes)]
            j = jurisdictions[(seed + idx * self.get_param("third_divisor")) % len(jurisdictions)]
            s = slots[(seed + idx * self.get_param("half_divisor")) % len(slots)]
            p = probes[(seed + idx * self.get_param("quarter_divisor")) % len(probes)]
            q = f"{a.replace('_', ' ')} {s.replace('_', ' ')} {p.replace('_', ' ')} {j}"
            out.append(
                {
                    "probe_id": f"prb-{content_sha256({'a': a, 'j': j, 's': s, 'p': p}, prefix_len)}",
                    "archetype": a,
                    "jurisdiction": j,
                    "slot": s,
                    "probe_type": p,
                    "query": q,
                }
            )
        return out

    def detect_gaps(self, probe_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Classify evaluated demand probes into critical gaps vs covered areas and emit prioritized missions."""
        floor = self.get_param("weak_coverage_threshold")
        gaps: List[Dict[str, Any]] = []
        covered = 0
        for row in probe_results:
            score = int(row.get("top_match_score", 0))
            if score < floor:
                gaps.append(
                    {
                        "probe_id": row["probe_id"],
                        "query": row["query"],
                        "top_match_score": score,
                        "deficit": floor - score,
                        "archetype": row.get("archetype"),
                        "slot": row.get("slot"),
                    }
                )
            else:
                covered += 1
        gaps.sort(key=lambda g: (-int(g["deficit"]), str(g["probe_id"])))
        return {
            "total_lattice_capacity": self.total_lattice_cells(),
            "probes_evaluated": len(probe_results),
            "covered_count": covered,
            "gap_count": len(gaps),
            "prioritized_gaps": gaps,
        }


class ScaleArchitecturePlanner:
    """
    Deterministic sharding & capacity planner for scaling Public Intel past 1,000,000+ rich bits
    without exceeding single-database SQLite/D1 storage limits or Vectorize index caps.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.params: Dict[str, int] = {}
        for key, axis in (self.spec.get("parameters") or {}).items():
            val = int(axis["active"])
            self.params[key] = max(int(axis["low"]), min(int(axis["high"]), val))
        self.site_index: List[Dict[str, Any]] = list(self.spec.get("site_index") or [])

    @classmethod
    def from_file(cls, path: Path) -> "ScaleArchitecturePlanner":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get_param(self, key: str) -> int:
        return int(self.params[key])

    def build_plan(self, target_bits: Optional[int] = None) -> Dict[str, Any]:
        goal = int(target_bits if target_bits is not None else self.get_param("target_public_bits"))
        avg_bytes = self.get_param("avg_rich_bit_bytes")
        mb_bytes = self.get_param("bytes_per_mb")
        shard_max_bytes = self.get_param("d1_shard_max_bytes_mb") * mb_bytes
        safe_shard_bytes = (shard_max_bytes * self.get_param("d1_shard_safety_pct")) // self.get_param("score_scale_max")

        total_bytes = goal * avg_bytes
        required_d1_shards = max(1, int(math.ceil(float(total_bytes) / float(max(1, safe_shard_bytes)))))
        vec_cap = self.get_param("vectorize_index_max_vectors")
        required_vector_indexes = max(1, int(math.ceil(float(goal) / float(max(1, vec_cap)))))

        # Source yield budget from the declarative Site Index
        tier_totals: Dict[str, int] = {}
        total_estimated_yield = 0
        for src in self.site_index:
            tier = str(src["tier"])
            yld = int(src.get("estimated_yield_bits", 0))
            tier_totals[tier] = tier_totals.get(tier, 0) + yld
            total_estimated_yield += yld

        rate_per_min = max(1, self.get_param("safe_ingest_bits_per_min"))
        est_minutes = int(math.ceil(float(goal) / float(rate_per_min)))
        est_days = round(
            float(est_minutes) / float(self.get_param("minutes_per_hour") * self.get_param("hours_per_day")),
            self.get_param("half_divisor"),
        )
        return {
            "target_public_bits": goal,
            "estimated_total_storage_mb": round(float(total_bytes) / float(mb_bytes), self.get_param("half_divisor")),
            "safe_shard_capacity_mb": round(float(safe_shard_bytes) / float(mb_bytes), self.get_param("half_divisor")),
            "required_d1_shards": required_d1_shards,
            "required_vectorize_indexes": required_vector_indexes,
            "site_index_source_count": len(self.site_index),
            "site_index_total_yield_bits": total_estimated_yield,
            "yield_covers_target": total_estimated_yield >= goal,
            "yield_by_tier": tier_totals,
            "polite_ingest_bits_per_min": rate_per_min,
            "estimated_continuous_ingest_days": est_days,
        }
