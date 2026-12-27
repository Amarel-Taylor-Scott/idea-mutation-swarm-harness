"""Zero-downtime warm-pool D1/Vectorize shard autoscaler, whale-tenant isolator, and AIMD worker autoscaler."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ShardSlot:
    """State of one D1 database shard inside the autoscaling warm pool."""

    shard_id: str
    binding: str
    state: str  # active | warm_standby | sealed_readonly
    bit_count: int = 0
    bytes_used: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class WarmPoolShardAutoscaler:
    """
    Solves static Cloudflare Worker D1/Vectorize binding constraints with a pre-warmed standby pool:
      - Pre-declares warm_standby D1 shard bindings (empty D1 DBs cost $0).
      - When active shard crosses shard_seal_watermark_pct (65% of 10 GB), atomically seals it readonly
        and promotes the next warm_standby shard to active in zero deploy cycles with zero write loss.
      - Emits control-plane provisioning webhook orders whenever warm_standby < min_warm_standby_shards.
      - Independently tracks Vectorize index fill and rotates to fresh vector index bindings at 80% of 5M.
      - Auto-isolates whale tenants exceeding whale_tenant_evict_bits onto dedicated cellular D1 DBs.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.params: Dict[str, int] = {}
        for key, axis in (self.spec.get("parameters") or {}).items():
            val = int(axis["active"])
            self.params[key] = max(int(axis["low"]), min(int(axis["high"]), val))

        self.shards: List[ShardSlot] = []
        self.vector_indexes: List[Dict[str, Any]] = [
            {"index_id": "vec_00", "state": "active", "vector_count": 0},
            {"index_id": "vec_01", "state": "warm_standby", "vector_count": 0},
        ]
        self.tenant_cells: Dict[str, str] = {}
        self.tenant_bit_counts: Dict[str, int] = {}
        self.provisioning_orders: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []

        # Bootstrap 1 active + initial_warm_standby_shards empty standby shards
        self._append_shard("active")
        for _ in range(self.get_param("initial_warm_standby_shards")):
            self._append_shard("warm_standby")

    @classmethod
    def from_file(cls, path: Path) -> "WarmPoolShardAutoscaler":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get_param(self, key: str) -> int:
        return int(self.params[key])

    def _append_shard(self, state: str) -> ShardSlot:
        idx = len(self.shards)
        slot = ShardSlot(
            shard_id=f"intel_shard_{idx:02d}",
            binding=f"INTEL_D1_SHARD_{idx:02d}",
            state=state,
        )
        self.shards.append(slot)
        return slot

    def _safe_shard_bytes(self) -> int:
        hard_b = self.get_param("d1_hard_limit_mb") * self.get_param("bytes_per_mb")
        return (hard_b * self.get_param("shard_seal_watermark_pct")) // self.get_param("score_scale_max")

    def _safe_vec_cap(self) -> int:
        return (
            self.get_param("vectorize_hard_limit_vectors")
            * self.get_param("vectorize_seal_watermark_pct")
        ) // self.get_param("score_scale_max")

    def active_shard(self) -> ShardSlot:
        for s in self.shards:
            if s.state == "active":
                return s
        raise RuntimeError("no_active_shard")

    def active_vector_index(self) -> Dict[str, Any]:
        for v in self.vector_indexes:
            if v["state"] == "active":
                return v
        raise RuntimeError("no_active_vector_index")

    def _rotate_shard(self) -> ShardSlot:
        cur = self.active_shard()
        cur.state = "sealed_readonly"
        standby = [s for s in self.shards if s.state == "warm_standby"]
        if not standby:
            # Emergency synchronous replenish if pool ran dry before webhook completed
            if len(self.shards) >= self.get_param("max_total_d1_shards"):
                raise RuntimeError("max_total_d1_shards_reached")
            standby = [self._append_shard("warm_standby")]
        promoted = standby[0]
        promoted.state = "active"
        self.events.append(
            {
                "event": "shard_rotated_zero_downtime",
                "sealed_shard": cur.shard_id,
                "sealed_bits": cur.bit_count,
                "promoted_shard": promoted.shard_id,
            }
        )
        self._check_replenish_standby()
        return promoted

    def _check_replenish_standby(self) -> None:
        standby_cnt = sum(1 for s in self.shards if s.state == "warm_standby")
        if standby_cnt < self.get_param("min_warm_standby_shards"):
            room = self.get_param("max_total_d1_shards") - len(self.shards)
            add_n = min(room, self.get_param("replenish_batch_shards"))
            created: List[str] = []
            for _ in range(max(0, add_n)):
                created.append(self._append_shard("warm_standby").shard_id)
            if created:
                self.provisioning_orders.append(
                    {
                        "action": "provision_d1_warm_standby",
                        "created_shards": created,
                        "total_shards": len(self.shards),
                    }
                )

    def _rotate_vector_index(self) -> Dict[str, Any]:
        cur = self.active_vector_index()
        cur["state"] = "sealed_readonly"
        standby = [v for v in self.vector_indexes if v["state"] == "warm_standby"]
        if not standby:
            nxt = {"index_id": f"vec_{len(self.vector_indexes):02d}", "state": "warm_standby", "vector_count": 0}
            self.vector_indexes.append(nxt)
            standby = [nxt]
        promoted = standby[0]
        promoted["state"] = "active"
        # Always keep 1 warm standby vector index queued
        if not any(v["state"] == "warm_standby" for v in self.vector_indexes):
            nxt = {"index_id": f"vec_{len(self.vector_indexes):02d}", "state": "warm_standby", "vector_count": 0}
            self.vector_indexes.append(nxt)
            self.provisioning_orders.append({"action": "provision_vectorize_index", "index_id": nxt["index_id"]})
        self.events.append(
            {
                "event": "vectorize_index_rotated",
                "sealed_index": cur["index_id"],
                "promoted_index": promoted["index_id"],
            }
        )
        return promoted

    def ingest_public_batch(self, bit_count: int, bytes_per_bit: Optional[int] = None) -> Dict[str, Any]:
        """Ingest a batch of public bits, auto-rotating D1 shards and Vectorize indexes seamlessly across watermarks."""
        bpb = int(bytes_per_bit if bytes_per_bit is not None else self.get_param("slim_hot_d1_bytes_per_bit"))
        safe_d1 = self._safe_shard_bytes()
        safe_vec = self._safe_vec_cap()
        remaining = max(0, int(bit_count))

        while remaining > 0:
            sh = self.active_shard()
            free_bits_d1 = max(0, (safe_d1 - sh.bytes_used) // max(1, bpb))
            if free_bits_d1 == 0:
                sh = self._rotate_shard()
                free_bits_d1 = max(1, (safe_d1 - sh.bytes_used) // max(1, bpb))

            vec = self.active_vector_index()
            free_vec = max(0, safe_vec - int(vec["vector_count"]))
            if free_vec == 0:
                vec = self._rotate_vector_index()
                free_vec = max(1, safe_vec - int(vec["vector_count"]))

            chunk = min(remaining, free_bits_d1, free_vec)
            sh.bit_count += chunk
            sh.bytes_used += chunk * bpb
            vec["vector_count"] = int(vec["vector_count"]) + chunk
            remaining -= chunk

        return self.summary()

    def record_tenant_growth(self, tenant_id: str, added_bits: int) -> Dict[str, Any]:
        """Auto-evict high-volume whale tenants from shared cellular D1 into dedicated isolated D1 databases."""
        prev = self.tenant_bit_counts.get(tenant_id, 0)
        total = prev + max(0, int(added_bits))
        self.tenant_bit_counts[tenant_id] = total
        evicted = False
        if total >= self.get_param("whale_tenant_evict_bits") and not str(self.tenant_cells.get(tenant_id, "")).startswith("dedicated_"):
            cell = f"dedicated_tenant_{tenant_id}"
            self.tenant_cells[tenant_id] = cell
            evicted = True
            self.events.append({"event": "whale_tenant_isolated", "tenant_id": tenant_id, "bits": total, "target_db": cell})
            self.provisioning_orders.append({"action": "provision_dedicated_tenant_d1", "tenant_id": tenant_id, "db_name": cell})
        elif tenant_id not in self.tenant_cells:
            self.tenant_cells[tenant_id] = "shared_tenant_cell_00"
        return {"tenant_id": tenant_id, "total_bits": total, "assigned_db": self.tenant_cells[tenant_id], "evicted_to_dedicated": evicted}

    def summary(self) -> Dict[str, Any]:
        total_bits = sum(s.bit_count for s in self.shards)
        total_mb = round(
            float(sum(s.bytes_used for s in self.shards)) / float(self.get_param("bytes_per_mb")),
            self.get_param("round_digits"),
        )
        return {
            "total_public_bits": total_bits,
            "total_hot_d1_mb": total_mb,
            "active_shard": self.active_shard().shard_id,
            "sealed_shards": [s.shard_id for s in self.shards if s.state == "sealed_readonly"],
            "warm_standby_shards": [s.shard_id for s in self.shards if s.state == "warm_standby"],
            "active_vector_index": self.active_vector_index()["index_id"],
            "total_vector_indexes": len(self.vector_indexes),
            "provisioning_orders_emitted": len(self.provisioning_orders),
            "rotation_events": len(self.events),
        }


class AimdSwarmWorkerAutoscaler:
    """
    Closed-loop AIMD (Additive Increase, Multiplicative Decrease) compute & ingestion pace autoscaler:
      - Scales worker concurrency UP smoothly across local -> free CI matrix -> budget-gated AWS Fargate Spot
        when durable queue backlog rises and live edge health is clean.
      - Scales DOWN multiplicatively (halves concurrency, doubles request spacing) immediately on any
        429/503 error spike or p95 latency degradation to protect Cloudflare D1 & upstream APIs.
      - Enforces a hard daily cloud spend ceiling so autoscaling never causes runaway cloud bills.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.params: Dict[str, int] = {}
        for key, axis in (self.spec.get("parameters") or {}).items():
            val = int(axis["active"])
            self.params[key] = max(int(axis["low"]), min(int(axis["high"]), val))
        self.current_workers = self.get_param("min_workers")
        self.current_pace_ms = self.get_param("default_pace_ms")

    @classmethod
    def from_file(cls, path: Path) -> "AimdSwarmWorkerAutoscaler":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get_param(self, key: str) -> int:
        return int(self.params[key])

    def step(
        self,
        queue_depth: int,
        p95_latency_ms: int,
        error_rate_pct: float,
        daily_spend_cents: int,
    ) -> Dict[str, Any]:
        """Compute next worker count, burst tier, and request pacing under AIMD + spend-cap guardrails."""
        budget_cap = self.get_param("daily_cloud_budget_cents")
        budget_exhausted = int(daily_spend_cents) >= budget_cap
        degraded = (
            int(p95_latency_ms) >= self.get_param("degraded_p95_ms_trigger")
            or float(error_rate_pct) >= float(self.get_param("degraded_error_rate_pct"))
        )
        healthy = (
            int(p95_latency_ms) <= self.get_param("healthy_p95_ms_max")
            and float(error_rate_pct) <= 0.0
        )

        # Effective max worker ceiling respects hard daily spend budget!
        max_local = self.get_param("max_local_workers")
        max_ci = self.get_param("max_free_ci_workers")
        max_cloud = max_ci if budget_exhausted else self.get_param("max_cloud_spot_workers")
        min_w = self.get_param("min_workers")
        backoff = self.get_param("multiplicative_backoff_factor")

        desired = max(
            min_w,
            int(math.ceil(float(max(0, int(queue_depth))) / float(max(1, self.get_param("queue_items_per_worker_target"))))),
        )
        desired = min(desired, max_cloud)

        action = "hold"
        if degraded:
            self.current_workers = max(min_w, self.current_workers // backoff)
            self.current_pace_ms = min(self.get_param("max_pace_ms"), self.current_pace_ms * backoff)
            action = "multiplicative_decrease_backpressure"
        elif desired > self.current_workers and healthy:
            self.current_workers = min(desired, self.current_workers + self.get_param("additive_worker_step"))
            self.current_pace_ms = max(
                self.get_param("min_pace_ms"),
                self.current_pace_ms - self.get_param("pace_additive_decrease_ms"),
            )
            action = "additive_increase_scale_up"
        elif desired < self.current_workers:
            self.current_workers = max(min_w, desired)
            action = "scale_down_idle"
        elif self.current_workers > max_cloud:
            self.current_workers = max_cloud
            action = "clamped_by_daily_budget"

        if self.current_workers <= max_local:
            burst_tier = "tier_1_local_systemd"
        elif self.current_workers <= max_ci:
            burst_tier = "tier_2_github_actions_matrix"
        else:
            burst_tier = "tier_3_aws_fargate_spot"

        return {
            "action": action,
            "workers": self.current_workers,
            "pace_ms": self.current_pace_ms,
            "active_burst_tier": burst_tier,
            "budget_exhausted_cloud_blocked": budget_exhausted,
            "boundary_saturated": self.current_workers >= max_cloud and desired > max_cloud,
        }
