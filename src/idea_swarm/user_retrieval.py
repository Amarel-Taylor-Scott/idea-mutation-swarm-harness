"""User-specific, trust-zone isolated, 5-axis contextual search and federated fallback retrieval engine."""

from __future__ import annotations

import copy
import datetime
import json
import math
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .canonical import content_sha256, normalize_token_set

CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
ACRONYM_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")


@dataclass
class UserRetrievalProfile:
    """Declarative per-user / per-tenant / per-client retrieval profile with strict isolation boundaries."""

    profile_id: str
    tenant_id: str
    allowed_zones: List[str] = field(default_factory=lambda: ["public_intel"])
    client_id: Optional[str] = None
    active_domains: List[str] = field(default_factory=list)
    preferred_languages: List[str] = field(default_factory=list)
    preferred_stack: List[str] = field(default_factory=list)
    jurisdiction: str = ""
    min_confidence_floor: int = 0
    freshness_sensitive: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class UserScopedRetrievalEngine:
    """
    Hybrid lexical + semantic + graph retrieval engine with:
      1. Hard Trust-Zone, Tenant, and Client Namespace Isolation (zero cross-tenant or cross-client leakage).
      2. Hyphen and camelCase symbol normalization for API & repo recall.
      3. Strict 5-axis separation (relevance, reliability, confidence, novelty, applicability) so contextual
         user fit boosts applicability without distorting factual confidence or auto-prioritizing one kind.
      4. Source-fingerprint deduplicated outcome-receipt learning (worked / stale / broken_link / irrelevant).
      5. Automatic federated external search fallback from the Site Index whenever top match < usable floor.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.params: Dict[str, int] = {}
        for key, axis in (self.spec.get("parameters") or {}).items():
            val = int(axis["active"])
            self.params[key] = max(int(axis["low"]), min(int(axis["high"]), val))
        self.site_index: List[Dict[str, Any]] = list(self.spec.get("site_index") or [])
        # Map: (profile_id, bit_id) -> {fingerprint: signed_delta}
        self._feedback_ledger: Dict[Tuple[str, str], Dict[str, int]] = {}

    @classmethod
    def from_file(cls, path: Path) -> "UserScopedRetrievalEngine":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get_param(self, key: str) -> int:
        return int(self.params[key])

    def _expand_tokens(self, text: str) -> Set[str]:
        """Split ACRONYMCamel, camelCase, hyphens, and underscores before token normalization."""
        expanded = ACRONYM_RE.sub(r"\1 \2", str(text or ""))
        expanded = CAMEL_RE.sub(r"\1 \2", expanded)
        expanded = expanded.replace("-", " ").replace("_", " ").replace("/", " ").replace(".", " ")
        return normalize_token_set(expanded)

    def _is_accessible(self, bit: Dict[str, Any], profile: UserRetrievalProfile) -> bool:
        """Hard trust-zone and tenant/client scope firewall."""
        zone = str(bit.get("trust_zone") or "public_intel")
        if zone not in profile.allowed_zones:
            return False
        if zone == "public_intel":
            return True
        bit_tenant = str(bit.get("tenant_id") or "")
        if not bit_tenant or bit_tenant != profile.tenant_id:
            return False
        if zone == "tenant_client_namespace":
            bit_client = str(bit.get("client_id") or "")
            if not profile.client_id or bit_client != profile.client_id:
                return False
        return True

    def record_outcome_receipt(
        self,
        profile_id: str,
        bit_id: str,
        outcome: str,
        source_fingerprint: str,
    ) -> Dict[str, Any]:
        """
        Record a real execution outcome receipt ('worked', 'stale', 'broken_link', 'irrelevant')
        deduplicated strictly by source_fingerprint so echoing workers cannot inflate or poison ranking.
        """
        key = (profile_id, bit_id)
        bucket = self._feedback_ledger.setdefault(key, {})
        fp = content_sha256({"bit": bit_id, "outcome": outcome, "fp": source_fingerprint}, self.get_param("hash_prefix_len"))
        if fp in bucket:
            return {"recorded": False, "duplicate_suppressed": True, "net_adjustment": self._net_feedback(profile_id, bit_id)}

        pos = self.get_param("feedback_step_positive")
        neg = self.get_param("feedback_step_negative")
        delta_map = {
            "worked": pos,
            "stale": -neg,
            "broken_link": -neg,
            "irrelevant": -(neg // self.get_param("half_divisor")),
        }
        delta = int(delta_map.get(outcome, 0))
        bucket[fp] = delta
        return {"recorded": True, "duplicate_suppressed": False, "net_adjustment": self._net_feedback(profile_id, bit_id)}

    def _net_feedback(self, profile_id: str, bit_id: str) -> int:
        cap = self.get_param("feedback_cap_abs")
        raw = sum((self._feedback_ledger.get((profile_id, bit_id)) or {}).values())
        return max(-cap, min(cap, raw))

    def _freshness_score(self, bit: Dict[str, Any], today: datetime.date) -> float:
        at_str = str(bit.get("at") or "").strip()
        if len(at_str) != len("YYYY-MM-DD"):
            return 1.0 / float(self.get_param("half_divisor"))
        try:
            d = datetime.date.fromisoformat(at_str)
            age_days = max(0, (today - d).days)
            half_life = float(self.get_param("freshness_half_life_days"))
            return math.exp(-float(age_days) / max(1.0, half_life))
        except ValueError:
            return 1.0 / float(self.get_param("half_divisor"))

    def _recommend_external_fallbacks(self, query: str, profile: UserRetrievalProfile) -> List[Dict[str, Any]]:
        q_tokens = self._expand_tokens(query) | self._expand_tokens(" ".join(profile.active_domains + profile.preferred_stack))
        scored: List[Tuple[int, str, Dict[str, Any]]] = []
        encoded_q = "+".join(sorted(self._expand_tokens(query)))
        for src in self.site_index:
            dom_tokens = self._expand_tokens(" ".join(src.get("domains") or []) + " " + str(src.get("name", "")))
            overlap = len(q_tokens & dom_tokens)
            scored.append((overlap, str(src["source_id"]), src))
        scored.sort(key=lambda item: (-item[0], item[1]))
        picks = scored[: self.get_param("fallback_site_limit")]
        return [
            {
                "source_id": src["source_id"],
                "name": src["name"],
                "tier": src["tier"],
                "needs_key": src["needs_key"],
                "formatted_url": str(src["endpoint_template"]).replace("{query}", encoded_q),
                "domain_overlap": ov,
            }
            for ov, _, src in picks
        ]

    def search(
        self,
        query: str,
        corpus: List[Dict[str, Any]],
        profile: UserRetrievalProfile,
        top_k: Optional[int] = None,
        today_iso: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run trust-zone isolated, profile-aware 5-axis retrieval with automatic federated fallback."""
        scale_max = float(self.get_param("score_scale_max"))
        limit = int(top_k if top_k is not None else self.get_param("default_top_k"))
        today = datetime.date.fromisoformat(today_iso) if today_iso else datetime.datetime.now(datetime.timezone.utc).date()

        q_tokens = self._expand_tokens(query)
        profile_ctx_tokens = self._expand_tokens(
            " ".join(profile.active_domains + profile.preferred_languages + profile.preferred_stack + [profile.jurisdiction])
        )

        w_words = float(self.get_param("weight_words_pct")) / scale_max
        w_meaning = float(self.get_param("weight_meaning_pct")) / scale_max
        w_conn = float(self.get_param("weight_connections_pct")) / scale_max
        w_ctx = float(self.get_param("weight_context_fit_pct")) / scale_max

        # Pass 1: filter by trust-zone & compute base lexical / semantic-proxy scores
        accessible = [b for b in corpus if self._is_accessible(b, profile)]
        blocked_count = len(corpus) - len(accessible)

        base_scores: Dict[str, float] = {}
        prelim: List[Dict[str, Any]] = []
        for bit in accessible:
            bid = str(bit.get("id") or bit.get("key") or "")
            conf = int(bit.get("level", self.get_param("usable_floor")))
            if conf < profile.min_confidence_floor:
                continue

            title_tokens = self._expand_tokens(
                " ".join([str(bit.get("title", "")), " ".join(bit.get("other_names") or [])])
            )
            body_tokens = self._expand_tokens(
                " ".join(
                    [
                        str(bit.get("text", "")),
                        str(bit.get("short", "")),
                        " ".join(bit.get("asked_as") or []),
                        " ".join(bit.get("labels") or []),
                        str(bit.get("topic", "")),
                    ]
                )
            )
            all_tokens = title_tokens | body_tokens

            # Lexical overlap (title weighted higher than body)
            if q_tokens:
                title_hit = float(len(q_tokens & title_tokens)) / float(len(q_tokens))
                all_hit = float(len(q_tokens & all_tokens)) / float(len(q_tokens))
                words_score = min(1.0, (title_hit + all_hit) / float(self.get_param("half_divisor")))
                # Semantic proxy: Jaccard + asked_as phrase overlap (or precomputed cosine if provided)
                asked_tokens = self._expand_tokens(" ".join(bit.get("asked_as") or []))
                asked_hit = float(len(q_tokens & asked_tokens)) / float(len(q_tokens)) if asked_tokens else 0.0
                meaning_score = float(bit.get("query_cosine", max(all_hit, asked_hit)))
            else:
                words_score = 0.0
                meaning_score = 0.0

            base_scores[bid] = max(words_score, meaning_score)
            prelim.append(
                {
                    "bit": bit,
                    "bit_id": bid,
                    "words_score": words_score,
                    "meaning_score": meaning_score,
                    "all_tokens": all_tokens,
                    "confidence": conf,
                }
            )

        # Pass 2: 1-hop graph connection boost + contextual applicability + deduplicated feedback receipts
        ranked: List[Dict[str, Any]] = []
        seen_topic_buckets: Set[str] = set()
        for item in prelim:
            bit = item["bit"]
            bid = item["bit_id"]
            conns = bit.get("connections") or []
            conn_score = 0.0
            for c in conns:
                target = str(c.get("to") or "")
                if target in base_scores:
                    conn_score = max(conn_score, base_scores[target])

            # Contextual user applicability (separate from factual confidence!)
            ctx_overlap = 0.0
            if profile_ctx_tokens:
                ctx_overlap = float(len(profile_ctx_tokens & item["all_tokens"])) / float(len(profile_ctx_tokens))
            fresh = self._freshness_score(bit, today)
            if profile.freshness_sensitive:
                applicability_raw = (ctx_overlap + fresh) / float(self.get_param("half_divisor"))
            else:
                applicability_raw = ctx_overlap if profile_ctx_tokens else fresh

            # Reliability from backing + deduplicated outcome feedback
            fb_adj = self._net_feedback(profile.profile_id, bid)
            has_primary = str(bit.get("link") or "").startswith("https://") or str(bit.get("trust_zone")) != "public_intel"
            base_rel = self.get_param("high_value_floor") if has_primary else self.get_param("usable_floor")
            reliability = max(0, min(self.get_param("score_scale_max"), base_rel + fb_adj))

            relevance = int(round(min(1.0, (w_words * item["words_score"] + w_meaning * item["meaning_score"] + w_conn * conn_score) / max(0.0 + 1.0 - w_ctx, 1.0 / scale_max)) * scale_max))
            applicability = int(round(min(1.0, applicability_raw) * scale_max))
            topic_key = str(bit.get("topic") or "general")
            novelty = self.get_param("score_scale_max") if topic_key not in seen_topic_buckets else self.get_param("usable_floor")

            # Composite ranking score strictly preserves factual reliability & relevance alongside contextual applicability
            composite = (
                (w_words * item["words_score"])
                + (w_meaning * item["meaning_score"])
                + (w_conn * conn_score)
                + (w_ctx * applicability_raw)
            ) * scale_max + float(fb_adj)
            composite_int = max(0, min(self.get_param("score_scale_max"), int(round(composite))))

            if item["words_score"] > 0.0 or item["meaning_score"] > 0.0 or conn_score > 0.0 or not q_tokens:
                ranked.append(
                    {
                        "id": bid,
                        "title": bit.get("title"),
                        "trust_zone": bit.get("trust_zone", "public_intel"),
                        "topic": topic_key,
                        "composite_match": composite_int,
                        "axes": {
                            "relevance": relevance,
                            "reliability": reliability,
                            "confidence": item["confidence"],
                            "novelty": novelty,
                            "applicability": applicability,
                        },
                        "feedback_adjustment": fb_adj,
                    }
                )
                seen_topic_buckets.add(topic_key)

        ranked.sort(key=lambda r: (-int(r["composite_match"]), -int(r["axes"]["reliability"]), str(r["id"])))
        top_results = ranked[:limit]
        top_score = int(top_results[0]["composite_match"]) if top_results else 0
        needs_fallback = top_score < self.get_param("fallback_trigger_floor")
        fallbacks = self._recommend_external_fallbacks(query, profile) if needs_fallback else []

        return {
            "profile_id": profile.profile_id,
            "tenant_id": profile.tenant_id,
            "client_id": profile.client_id,
            "query": query,
            "accessible_corpus_size": len(accessible),
            "trust_zone_blocked_count": blocked_count,
            "top_match_score": top_score,
            "results": top_results,
            "external_fallback_triggered": needs_fallback,
            "external_fallback_sources": fallbacks,
        }
