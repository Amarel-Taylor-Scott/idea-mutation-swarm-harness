"""Content-addressed multi-mirror federated storage router (Cloudflare R2, GitHub, HuggingFace, AWS S3, Private Cold Vault)."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class StorageLocatorManifest:
    """Immutable content-addressed locator listing ranked storage mirrors and enforced policy guards."""

    artifact_id: str
    sha256: str
    size_bytes: int
    visibility: str
    artifact_format: str
    expected_rpm: int
    primary_provider: str
    mirrors: List[Dict[str, Any]]
    rejected_providers: Dict[str, str]
    baltor_blob_relpath: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FederatedStorageRouter:
    """
    Baltor-inspired content-addressed multi-mirror storage placement and failover engine.
    Routes every artifact across Cloudflare R2, GitHub Raw, HuggingFace Parquet, AWS S3 ETL, and
    Private Cold Vault (e.g., rclone Google Drive) while strictly enforcing:
      - Trust-Zone firewall: private/PII artifacts NEVER land on public GitHub or HuggingFace.
      - Egress & quota protection: high-QPS public hot serving NEVER hits AWS S3 internet egress ($0.09/GB)
        or Google Drive public links (24h quotas & >100 MB virus-scan interstitials).
      - Single-file size limits: objects > github_max_single_file_mb route to HuggingFace Parquet + R2 instead of GitHub.
      - Cryptographic integrity verification on mirror read/failover.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.params: Dict[str, int] = {}
        for key, axis in (self.spec.get("parameters") or {}).items():
            val = int(axis["active"])
            self.params[key] = max(int(axis["low"]), min(int(axis["high"]), val))
        self.providers: Dict[str, Dict[str, Any]] = {
            str(p["provider_id"]): dict(p) for p in (self.spec.get("storage_providers") or [])
        }

    @classmethod
    def from_file(cls, path: Path) -> "FederatedStorageRouter":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get_param(self, key: str) -> int:
        return int(self.params[key])

    def content_digest(self, payload_bytes: bytes) -> str:
        return hashlib.sha256(payload_bytes).hexdigest()

    def plan_placement(
        self,
        artifact_id: str,
        payload_bytes: bytes,
        visibility: str,
        artifact_format: str = "jsonl",
        expected_rpm: int = 0,
        org: str = "Amarel-Taylor-Scott",
        repo: str = "teleion-public-cas-mirror",
    ) -> StorageLocatorManifest:
        """Select optimal primary + fallback mirrors for an artifact with explicit rejection reasons."""
        sha = self.content_digest(payload_bytes)
        prefix = sha[: self.get_param("blob_fanout_prefix_len")]
        size_bytes = len(payload_bytes)
        size_mb = float(size_bytes) / float(self.get_param("bytes_per_mb"))
        is_public = visibility == "public"
        high_qps = int(expected_rpm) >= self.get_param("high_qps_threshold_rpm")
        gh_cap_mb = float(self.get_param("github_max_single_file_mb"))
        blob_rel = f"blobs/sha256/{prefix}/{sha}"

        accepted: List[Dict[str, Any]] = []
        rejected: Dict[str, str] = {}

        for pid, p in self.providers.items():
            if is_public:
                # Private-only internal/cold backends cannot be public serving mirrors
                if pid == "gdrive_private_vault":
                    rejected[pid] = "blocked_for_public_serving_quota_and_interstitial_hazard"
                    continue
                if pid == "aws_s3_etl" and high_qps:
                    rejected[pid] = "blocked_for_high_qps_public_egress_cost"
                    continue
                if pid == "github_raw" and size_mb > gh_cap_mb:
                    rejected[pid] = "exceeds_github_single_file_limit_mb"
                    continue
                if pid == "huggingface_parquet" and artifact_format not in ("parquet", "arrow", "jsonl", "sqlite"):
                    rejected[pid] = "format_not_bulk_dataset"
                    continue
                if not p.get("allows_public") and pid != "aws_s3_etl":
                    rejected[pid] = "provider_not_public"
                    continue
            else:
                if not p.get("allows_private"):
                    rejected[pid] = "trust_zone_firewall_blocks_private_payload_on_public_host"
                    continue

            if size_mb > float(p.get("max_single_object_mb", 0)):
                rejected[pid] = "exceeds_provider_max_object_size"
                continue

            url = str(p["url_template"]).format(prefix=prefix, sha256=sha, org=org, repo=repo)
            # Rank: zero-egress hot serving first for public; R2 -> S3 -> Cold Vault for private
            rank = self._priority_rank(pid, is_public, artifact_format, size_mb)
            accepted.append(
                {
                    "provider_id": pid,
                    "role": "pending",
                    "priority_rank": rank,
                    "locator": url,
                    "egress_usd_per_gb": float(p["egress_usd_per_gb"]),
                    "supports_range_reads": bool(p["supports_range_reads"]),
                }
            )

        accepted.sort(key=lambda m: (int(m["priority_rank"]), str(m["provider_id"])))
        for idx, m in enumerate(accepted):
            if idx == 0:
                m["role"] = "primary_hot"
            elif m["provider_id"] in ("aws_s3_etl", "gdrive_private_vault"):
                m["role"] = "dr_or_cold_replica"
            else:
                m["role"] = "free_public_mirror"

        primary = accepted[0]["provider_id"] if accepted else "none"
        return StorageLocatorManifest(
            artifact_id=artifact_id,
            sha256=sha,
            size_bytes=size_bytes,
            visibility=visibility,
            artifact_format=artifact_format,
            expected_rpm=int(expected_rpm),
            primary_provider=primary,
            mirrors=accepted,
            rejected_providers=rejected,
            baltor_blob_relpath=blob_rel,
        )

    def _priority_rank(self, provider_id: str, is_public: bool, artifact_format: str, size_mb: float) -> int:
        order_public_bulk = ["cloudflare_r2", "huggingface_parquet", "github_raw", "aws_s3_etl"]
        order_public_small = ["cloudflare_r2", "github_raw", "huggingface_parquet", "aws_s3_etl"]
        order_private = ["cloudflare_r2", "aws_s3_etl", "gdrive_private_vault"]
        if not is_public:
            return order_private.index(provider_id) if provider_id in order_private else len(order_private)
        is_bulk = artifact_format in ("parquet", "sqlite") or size_mb > float(self.get_param("github_max_single_file_mb"))
        order = order_public_bulk if is_bulk else order_public_small
        return order.index(provider_id) if provider_id in order else len(order)

    def verify_mirror_bytes(self, manifest: StorageLocatorManifest, fetched_bytes: bytes) -> Dict[str, Any]:
        """Verify cryptographic SHA-256 integrity of bytes fetched from any primary or failover mirror."""
        actual = self.content_digest(fetched_bytes)
        ok = actual == manifest.sha256 and len(fetched_bytes) == manifest.size_bytes
        return {
            "artifact_id": manifest.artifact_id,
            "verified": ok,
            "expected_sha256": manifest.sha256,
            "actual_sha256": actual,
            "size_match": len(fetched_bytes) == manifest.size_bytes,
        }
