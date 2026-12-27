"""Grid-governed Cold-Lake R2 shard client, 1-call Build Kit client, and deduplicated OutcomeReceiptLearner."""

from __future__ import annotations

import copy
import datetime
import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from .canonical import content_sha256, normalize_token_set


class OutcomeReceiptLearner:
    """
    Source-fingerprint-deduplicated outcome receipt aggregator with TAEDRI Winner's-Curse shrinkage.
    Ensures N echoing workers presenting the same source_fingerprint never inflate reliability scores.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.params: Dict[str, int] = {
            k: max(int(ax["low"]), min(int(ax["high"]), int(ax["active"])))
            for k, ax in (self.spec.get("parameters") or {}).items()
        }
        self.allowed_verdicts = set(self.spec.get("allowed_verdicts") or ["worked", "partial", "stale", "broken_link"])
        self._records: Dict[str, Dict[str, Dict[str, Any]]] = {}

    @classmethod
    def from_file(cls, path: Path) -> "OutcomeReceiptLearner":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def _weight_of(self, verdict: str) -> int:
        if verdict == "worked":
            return self.params["weight_worked"]
        if verdict == "partial":
            return self.params["weight_partial"]
        if verdict == "stale":
            return self.params["weight_stale"]
        return self.params["weight_broken_link"]

    def record_outcome(
        self,
        bit_id: str,
        verdict: str,
        source_fingerprint: str,
        context_tag: str = "general",
        note: str = "",
    ) -> Dict[str, Any]:
        v = str(verdict or "").strip().lower()
        if v not in self.allowed_verdicts:
            raise ValueError(f"Unsupported verdict: {v}")
        fp_hash = content_sha256({"fp": str(source_fingerprint).strip().lower()}, self.params["hash_prefix_len"])
        bucket = self._records.setdefault(str(bit_id), {})
        entry = {
            "bit_id": str(bit_id),
            "verdict": v,
            "weight": self._weight_of(v),
            "source_fingerprint_hash": fp_hash,
            "context_tag": str(context_tag or "general"),
            "note": str(note or ""),
            "recorded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        }
        bucket[fp_hash] = entry
        return entry

    def summarize_bit(self, bit_id: str) -> Dict[str, Any]:
        entries = list((self._records.get(str(bit_id)) or {}).values())
        counts = {v: 0 for v in sorted(self.allowed_verdicts)}
        total_w = 0.0
        for e in entries:
            counts[e["verdict"]] = counts.get(e["verdict"], 0) + 1
            total_w += float(e["weight"])
        n = len(entries)
        prior_m = float(self.params["shrinkage_prior_strength"])
        prior_base = float(self.params["shrinkage_baseline_score"])
        raw_mean = (total_w / float(n)) if n > 0 else prior_base
        eb = ((float(n) * raw_mean) + (prior_m * prior_base)) / (float(n) + prior_m)
        digits = self.params["round_digits"]
        return {
            "bit_id": str(bit_id),
            "unique_sources": n,
            "counts": counts,
            "raw_mean_score": round(raw_mean, digits),
            "shrinkage_adjusted_reliability": round(eb, digits),
        }


class ColdLakeAndBuildKitClient:
    """Query local or remote sharded Cold-Lake R2 catalogs and 1-call Build Kits cleanly."""

    def __init__(self, grid_spec: Dict[str, Any], base_url: str = "https://intel.teleionlabs.com") -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.base_url = base_url.rstrip("/")
        self.params: Dict[str, int] = {
            k: max(int(ax["low"]), min(int(ax["high"]), int(ax["active"])))
            for k, ax in (self.spec.get("parameters") or {}).items()
        }

    @classmethod
    def from_file(cls, path: Path, base_url: str = "https://intel.teleionlabs.com") -> "ColdLakeAndBuildKitClient":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), base_url=base_url)

    def search_local_cold_lake(self, manifest: Dict[str, Any], shards_by_key: Dict[str, Dict[str, Any]], query: str) -> Dict[str, Any]:
        """Deterministic offline Cold-Lake shard matcher mirroring the Cloudflare Edge Worker."""
        q_toks = normalize_token_set(query)
        pypi_map = manifest.get("pypi_packages") or {}
        concept_map = manifest.get("concept_buckets") or {}
        chosen_keys: List[str] = []
        max_shards = self.params["max_shards_per_query"]
        for tok in sorted(q_toks):
            for pkg, info in pypi_map.items():
                if pkg.lower() == tok and info.get("key") not in chosen_keys and len(chosen_keys) < max_shards:
                    chosen_keys.append(str(info["key"]))
            if tok in concept_map and concept_map[tok].get("key") not in chosen_keys and len(chosen_keys) < max_shards:
                chosen_keys.append(str(concept_map[tok]["key"]))

        scored: List[Dict[str, Any]] = []
        seen_ids = set()
        scale_max = float(self.params["score_scale_max"])
        for key in chosen_keys:
            for item in (shards_by_key.get(key) or {}).get("items") or []:
                iid = str(item.get("id") or "")
                if not iid or iid in seen_ids:
                    continue
                seen_ids.add(iid)
                blob_toks = normalize_token_set(
                    f"{item.get('title', '')} {item.get('pkg', '')} {item.get('input_edge', '')} {item.get('output_edge', '')}"
                )
                hits = len(q_toks & blob_toks)
                if q_toks and hits == 0:
                    continue
                score = int(round((float(hits) / float(max(1, len(q_toks)))) * scale_max))
                scored.append({**item, "r2_shard_key": key, "match_score": min(self.params["score_scale_max"], score)})
        scored.sort(key=lambda r: (-int(r["match_score"]), str(r.get("title") or "")))
        top = scored[: self.params["default_limit"]]
        return {
            "query": query,
            "d1_queries_used": 0,
            "shards_loaded": chosen_keys,
            "count": len(top),
            "items": top,
        }

    def fetch_live_build_kit(self, query: str) -> Dict[str, Any]:
        url = f"{self.base_url}/build-kit.json?q={urllib.parse.quote(query)}"
        req = urllib.request.Request(url, headers={"User-Agent": "idea-swarm-client/1.1"})
        with urllib.request.urlopen(req, timeout=self.params["http_timeout_seconds"]) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def fetch_live_cold_lake(self, query: str = "") -> Dict[str, Any]:
        qs = f"?q={urllib.parse.quote(query)}" if query else ""
        url = f"{self.base_url}/cold-lake.json{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "idea-swarm-client/1.1"})
        with urllib.request.urlopen(req, timeout=self.params["http_timeout_seconds"]) as resp:
            return json.loads(resp.read().decode("utf-8"))
