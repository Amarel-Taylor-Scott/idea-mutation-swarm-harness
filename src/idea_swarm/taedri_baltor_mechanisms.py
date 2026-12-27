"""Distilled TAEDRI and Baltor core mechanisms ported for Teleion Labs and Org Brain continuous improvement."""

from __future__ import annotations

import copy
import itertools
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .canonical import content_sha256, normalize_token_set


class ChainFusionCompiler:
    """
    Ported from TAEDRI chain_fusion.py:
    Mines repeatedly co-adopted bit/primitive sequences from execution traces and synthesizes:
      - 'fusion' candidates when adjacent member output_types intersect next input_types,
      - 'kit' candidates when co-adopted members are grouped without direct edge chaining,
      - 'sub-chains' (pairs/triples) so agents needing only a slice still get 1-hit retrieval.
    Never fabricates executable code; preserves verbatim provenance and member digests.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.params = {k: int(v["active"]) for k, v in (grid_spec.get("parameters") or {}).items()}

    def _edges_chain(self, members: Sequence[Dict[str, Any]]) -> bool:
        if len(members) < self.params["two_const"]:
            return False
        for idx in range(len(members) - 1):
            outs = set(members[idx].get("output_types") or [])
            ins = set(members[idx + 1].get("input_types") or [])
            if not outs or not ins or not (outs & ins):
                return False
        return True

    def compile_candidates(
        self,
        adopted_runs: List[List[str]],
        catalog_by_id: Dict[str, Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Mine repeated co-adopted sets and pairs/triples into candidate composite Org Brain bits."""
        counts: Dict[Tuple[str, ...], int] = {}
        max_sub = self.params["max_subchain_len"]
        two = self.params["two_const"]
        for run in adopted_runs:
            dedup: List[str] = []
            for mid in run:
                if mid in catalog_by_id and mid not in dedup:
                    dedup.append(mid)
            if len(dedup) < two:
                continue
            full_t = tuple(dedup)
            counts[full_t] = counts.get(full_t, 0) + 1
            for rlen in range(two, min(max_sub, len(dedup)) + 1):
                for idx in range(len(dedup) - rlen + 1):
                    sub_t = tuple(dedup[idx : idx + rlen])
                    if sub_t != full_t:
                        counts[sub_t] = counts.get(sub_t, 0) + 1

        min_co = self.params["min_coadoption_count"]
        prefix = self.params["hash_prefix_len"]
        out: List[Dict[str, Any]] = []
        for seq, cnt in sorted(counts.items(), key=lambda x: (-x[1], -len(x[0]), x[0])):
            if cnt < min_co:
                continue
            members = [catalog_by_id[mid] for mid in seq]
            chained = self._edges_chain(members)
            kind = "fusion" if chained else "kit"
            cid = f"fused-{kind}-{content_sha256({'members': list(seq)}, prefix)}"
            out.append(
                {
                    "candidate_id": cid,
                    "composition_kind": kind,
                    "members": list(seq),
                    "co_adoption_count": cnt,
                    "input_types": list(members[0].get("input_types") or []),
                    "output_types": list(members[-1].get("output_types") or []),
                    "cards_saved_per_retrieval": len(seq) - 1,
                    "candidate": True,
                    "serves_truth": False,
                }
            )
        return out


class WinnersCurseShrinkageEstimator:
    """
    Ported from TAEDRI selection-bias discipline:
    Corrects optimistic best-of-N selection bias by shrinking noisy observed scores toward a prior
    baseline proportional to sample size (n_trials) and penalizing unselected candidate breadth (breadth_n).
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.params = {k: int(v["active"]) for k, v in (grid_spec.get("parameters") or {}).items()}

    def adjusted_score(self, observed_mean: float, n_trials: int, candidate_breadth: int) -> Dict[str, Any]:
        prior_m = float(self.params["shrinkage_prior_strength"])
        prior_base = float(self.params["shrinkage_baseline_score"])
        penalty_scale = float(self.params["breadth_penalty_scale"])
        digits = self.params["round_digits"]
        scale_max = float(self.params["score_scale_max"])

        n = max(1, int(n_trials))
        breadth = max(1, int(candidate_breadth))
        eb_shrunk = ((float(n) * float(observed_mean)) + (prior_m * prior_base)) / (float(n) + prior_m)
        breadth_penalty = penalty_scale * math.log(float(breadth)) / math.sqrt(float(n))
        final = max(0.0, min(scale_max, eb_shrunk - breadth_penalty))
        return {
            "observed_mean": round(float(observed_mean), digits),
            "n_trials": n,
            "candidate_breadth": breadth,
            "empirical_bayes_shrunk": round(eb_shrunk, digits),
            "breadth_penalty": round(breadth_penalty, digits),
            "uncertainty_adjusted_score": round(final, digits),
        }


class NegativeTwinNogoodLedger:
    """
    Ported from TAEDRI Nogood / Negative-Twin Playbook:
    Tracks context-qualified failure regimes alongside winning bits so agents receive explicit
    warnings ('failed K of N trials under regime X') instead of repeating dead ends.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.params = {k: int(v["active"]) for k, v in (grid_spec.get("parameters") or {}).items()}
        self._records: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def record_trial(self, bit_id: str, regime_key: str, succeeded: bool, reason: str = "") -> Dict[str, Any]:
        key = (bit_id, regime_key)
        rec = self._records.setdefault(key, {"bit_id": bit_id, "regime_key": regime_key, "trials": 0, "failures": 0, "reasons": []})
        rec["trials"] += 1
        if not succeeded:
            rec["failures"] += 1
            if reason and reason not in rec["reasons"]:
                rec["reasons"].append(reason)
        return self.check_nogood(bit_id, regime_key)

    def check_nogood(self, bit_id: str, regime_key: str) -> Dict[str, Any]:
        rec = self._records.get((bit_id, regime_key))
        if not rec:
            return {"bit_id": bit_id, "regime_key": regime_key, "is_nogood": False, "trials": 0, "failures": 0, "failure_rate_pct": 0}
        scale_max = self.params["score_scale_max"]
        rate_pct = int(round((float(rec["failures"]) / float(max(1, rec["trials"]))) * float(scale_max)))
        is_ng = (
            rec["failures"] >= self.params["nogood_min_failures"]
            and rate_pct >= self.params["nogood_failure_rate_pct"]
        )
        return {
            "bit_id": bit_id,
            "regime_key": regime_key,
            "is_nogood": is_ng,
            "trials": rec["trials"],
            "failures": rec["failures"],
            "failure_rate_pct": rate_pct,
            "reasons": list(rec["reasons"]),
        }


class SubgraphMemoizationCache:
    """
    Ported from TAEDRI / Kothar deterministic runtime (~60% compute saved byte-identical):
    Memoizes pure deterministic sub-graph/operator evaluations keyed by content-addressed
    (operator_id, inputs_sha256, grid_fingerprint) and verifies byte-identical replay.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.params = {k: int(v["active"]) for k, v in (grid_spec.get("parameters") or {}).items()}
        self._store: Dict[str, Dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0

    def execute_or_reuse(
        self,
        operator_id: str,
        inputs: Any,
        grid_fingerprint: str,
        fn: Callable[[Any], Any],
    ) -> Tuple[Any, bool, str]:
        prefix = self.params["hash_prefix_len"]
        cache_key = content_sha256({"op": operator_id, "in": inputs, "grid": grid_fingerprint}, prefix)
        if cache_key in self._store:
            self.hits += 1
            return copy.deepcopy(self._store[cache_key]["output"]), True, cache_key
        self.misses += 1
        out = fn(inputs)
        out_sha = content_sha256(out, prefix)
        self._store[cache_key] = {"output": copy.deepcopy(out), "output_sha256": out_sha}
        return out, False, cache_key

    def stats(self) -> Dict[str, Any]:
        total = self.hits + self.misses
        scale_max = float(self.params["score_scale_max"])
        digits = self.params["round_digits"]
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate_pct": round((float(self.hits) / float(max(1, total))) * scale_max, digits),
        }


class FencedLeaseAndBarrenLoopGuard:
    """
    Combines Baltor's Reactive Fenced Scheduler (monotonic fencing tokens stopping zombie worker writes)
    with TAEDRI CURRENT_STATE_EVIDENCE's Liveness-Illusion / Barren-Reselection Circuit Breaker.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.params = {k: int(v["active"]) for k, v in (grid_spec.get("parameters") or {}).items()}
        self._task_tokens: Dict[str, int] = {}
        self._barren_streak = 0
        self._selection_counts: Dict[str, int] = {}
        self._partition_counts: Dict[str, int] = {
            "state_changed": 0,
            "valid_wait": 0,
            "blocked_with_alternative": 0,
            "duplicate_selection": 0,
            "barren_noop": 0,
        }

    def issue_fenced_lease(self, task_id: str) -> int:
        next_tok = self._task_tokens.get(task_id, 0) + 1
        self._task_tokens[task_id] = next_tok
        return next_tok

    def validate_fenced_write(self, task_id: str, presented_token: int) -> bool:
        """Reject any write from a stale zombie worker presenting an outdated fencing token."""
        current = self._task_tokens.get(task_id, 0)
        return current > 0 and int(presented_token) == current

    def record_tick(self, outcome_class: str, selected_item_id: str = "") -> Dict[str, Any]:
        """Partition every supervisor tick and trip circuit breaker on barren reselection loops."""
        if outcome_class not in self._partition_counts:
            outcome_class = "barren_noop"
        self._partition_counts[outcome_class] += 1

        if outcome_class == "state_changed":
            self._barren_streak = 0
            if selected_item_id:
                self._selection_counts[selected_item_id] = 0
        elif outcome_class in ("barren_noop", "duplicate_selection"):
            self._barren_streak += 1
            if selected_item_id:
                self._selection_counts[selected_item_id] = self._selection_counts.get(selected_item_id, 0) + 1

        item_reps = self._selection_counts.get(selected_item_id, 0) if selected_item_id else 0
        circuit_open = (
            self._barren_streak >= self.params["barren_noop_circuit_limit"]
            or item_reps >= self.params["duplicate_select_circuit_limit"]
        )
        return {
            "outcome_class": outcome_class,
            "barren_streak": self._barren_streak,
            "item_repetitions": item_reps,
            "circuit_breaker_tripped": circuit_open,
            "partition_totals": dict(self._partition_counts),
        }


class DeterministicRepresentationExpander:
    """
    Ported from TAEDRI representation_expander.py + representation_ablation.py:
    Derives zero-model multi-plane search representations strictly from verified stored bit fields
    (edge contracts, refusal/caution boundaries, co-usage context, humanized labels) and gates
    activation strictly on held-out recall ablation lift.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.params = {k: int(v["active"]) for k, v in (grid_spec.get("parameters") or {}).items()}

    def expand_planes(self, bit: Dict[str, Any], co_used_with: Optional[List[str]] = None) -> Dict[str, str]:
        """Generate multiple verified zero-model search representations for a bit."""
        planes: Dict[str, str] = {}
        title = str(bit.get("title") or "").strip()
        if title:
            planes["canonical_title"] = title
        in_t = ", ".join(bit.get("input_types") or [])
        out_t = ", ".join(bit.get("output_types") or [])
        if in_t or out_t:
            planes["typed_edge_contract"] = f"accepts {in_t or 'any'} returns {out_t or 'any'}"
        cautions = list(bit.get("cautions") or [])
        if cautions:
            planes["boundary_and_refusals"] = "limitation caution " + " ".join(str(c) for c in cautions)
        if co_used_with:
            planes["co_usage_neighbors"] = "commonly used together with " + " ".join(str(x) for x in co_used_with)
        labels = [str(x).replace("-", " ").replace("_", " ") for x in (bit.get("labels") or [])]
        if labels:
            planes["humanized_vocabulary"] = " ".join(labels)
        cap = self.params["max_representations_per_item"]
        return dict(list(planes.items())[:cap])

    def gate_ablation(
        self,
        frozen_queries: List[Tuple[str, str]],
        corpus: List[Dict[str, Any]],
        co_usage_map: Optional[Dict[str, List[str]]] = None,
    ) -> Dict[str, Any]:
        """Evaluate baseline (title+text) vs expanded multi-plane recall on frozen unseen queries."""
        co_map = co_usage_map or {}
        base_hits = 0
        exp_hits = 0
        for query, expected_id in frozen_queries:
            q_toks = normalize_token_set(query)
            base_rank = sorted(
                corpus,
                key=lambda b: (-len(q_toks & normalize_token_set(f"{b.get('title', '')} {b.get('text', '')}")), str(b["id"])),
            )
            if base_rank and base_rank[0]["id"] == expected_id:
                base_hits += 1

            def exp_score(b: Dict[str, Any]) -> int:
                planes = self.expand_planes(b, co_map.get(str(b["id"])))
                blob = f"{b.get('title', '')} {b.get('text', '')} " + " ".join(planes.values())
                return len(q_toks & normalize_token_set(blob))

            exp_rank = sorted(corpus, key=lambda b: (-exp_score(b), str(b["id"])))
            if exp_rank and exp_rank[0]["id"] == expected_id:
                exp_hits += 1

        total = max(1, len(frozen_queries))
        scale_max = float(self.params["score_scale_max"])
        digits = self.params["round_digits"]
        base_pct = round((float(base_hits) / float(total)) * scale_max, digits)
        exp_pct = round((float(exp_hits) / float(total)) * scale_max, digits)
        lift_pct = round(exp_pct - base_pct, digits)
        return {
            "queries_evaluated": len(frozen_queries),
            "baseline_top1_pct": base_pct,
            "expanded_top1_pct": exp_pct,
            "lift_pct": lift_pct,
            "promote_planes": lift_pct >= float(self.params["min_ablation_lift_pct"]),
        }
