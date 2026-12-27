"""Context-aware intent/problem-solution/situation/preference retrieval, EmbeddingSpace registry, and typed DAG RouteIR solver."""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .canonical import content_sha256, normalize_token_set
from .north_star_adapters import DeterministicAdapterSynthesizer, TypedObjectSchema


@dataclass(frozen=True)
class EmbeddingSpace:
    """Content-addressed identity of one vector space (ported from TAEDRI static_architecture/retrieval.py)."""

    model: str
    revision: str
    dims: int
    normalization: str = "l2"
    distance: str = "cosine"
    matryoshka_prefixes: Tuple[int, ...] = ()

    def space_id(self, prefix_len: int) -> str:
        return content_sha256(
            {
                "model": self.model,
                "revision": self.revision,
                "dims": int(self.dims),
                "normalization": self.normalization,
                "distance": self.distance,
            },
            prefix_len,
        )


class EmbeddingSpaceRegistry:
    """Fail-closed EmbeddingSpace validator supporting Matryoshka prefix truncation and multi-channel planes."""

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.params: Dict[str, int] = {
            k: max(int(ax["low"]), min(int(ax["high"]), int(ax["active"])))
            for k, ax in (self.spec.get("parameters") or {}).items()
        }
        self.channels: Tuple[str, ...] = tuple(self.spec.get("embedding_channels") or ())
        self._spaces: Dict[str, EmbeddingSpace] = {}

    @classmethod
    def from_file(cls, path: Path) -> "EmbeddingSpaceRegistry":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def register(self, space: EmbeddingSpace) -> str:
        sid = space.space_id(self.params["hash_prefix_len"])
        self._spaces[sid] = space
        return sid

    def check_compatibility(self, query_space: EmbeddingSpace, index_space: EmbeddingSpace) -> Dict[str, Any]:
        """Verify two embedding spaces are comparable (exact match or declared Matryoshka truncation)."""
        plen = self.params["hash_prefix_len"]
        q_id = query_space.space_id(plen)
        i_id = index_space.space_id(plen)
        if q_id == i_id:
            return {"compatible": True, "mode": "exact_space_match", "query_space_id": q_id, "index_space_id": i_id}
        same_family = (
            query_space.model == index_space.model
            and query_space.revision == index_space.revision
            and query_space.normalization == index_space.normalization
            and query_space.distance == index_space.distance
        )
        if same_family and int(query_space.dims) in set(index_space.matryoshka_prefixes) and int(query_space.dims) < int(index_space.dims):
            return {
                "compatible": True,
                "mode": "matryoshka_prefix_truncation",
                "query_space_id": q_id,
                "index_space_id": i_id,
                "truncate_to_dims": int(query_space.dims),
            }
        return {
            "compatible": False,
            "mode": "space_mismatch_fail_closed",
            "query_space_id": q_id,
            "index_space_id": i_id,
            "error": "vectors from different embedding spaces are never comparable without explicit reindex",
        }


@dataclass
class FacetFilter:
    """Fail-closed search-time facet filter (require = hard fail-closed, exclude = hard block, prefer = soft rank)."""

    require: Dict[str, List[str]] = field(default_factory=dict)
    prefer: Dict[str, List[str]] = field(default_factory=dict)
    exclude: Dict[str, List[str]] = field(default_factory=dict)

    def evaluate(self, facets: Dict[str, Any]) -> Tuple[bool, int, List[str]]:
        reasons: List[str] = []
        for k, wanted in self.require.items():
            have = facets.get(k)
            if have in (None, "", [], ()):
                return False, 0, [f"required_facet_absent:{k}"]
            have_set = {str(x).lower() for x in have} if isinstance(have, (list, tuple, set)) else {str(have).lower()}
            want_set = {str(x).lower() for x in wanted}
            if not (have_set & want_set):
                return False, 0, [f"required_facet_mismatch:{k}"]
            reasons.append(f"require_ok:{k}")
        for k, blocked in self.exclude.items():
            have = facets.get(k)
            if have in (None, "", [], ()):
                continue
            have_set = {str(x).lower() for x in have} if isinstance(have, (list, tuple, set)) else {str(have).lower()}
            block_set = {str(x).lower() for x in blocked}
            if have_set & block_set:
                return False, 0, [f"excluded_facet:{k}"]
        pref_hits = 0
        for k, preferred in self.prefer.items():
            have = facets.get(k)
            if have in (None, "", [], ()):
                continue
            have_set = {str(x).lower() for x in have} if isinstance(have, (list, tuple, set)) else {str(have).lower()}
            pref_set = {str(x).lower() for x in preferred}
            if have_set & pref_set:
                pref_hits += 1
                reasons.append(f"prefer_hit:{k}")
        return True, pref_hits, reasons


class PromptContextProfiler:
    """
    Deterministic multi-lens profiler extracting intent, problem->solution pairs, situation facets,
    operating profile (jurisdiction, stack, operating sector), and prompt preferences from any prompt + user profile.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.params: Dict[str, int] = {
            k: max(int(ax["low"]), min(int(ax["high"]), int(ax["active"])))
            for k, ax in (self.spec.get("parameters") or {}).items()
        }

    @classmethod
    def from_file(cls, path: Path) -> "PromptContextProfiler":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def profile_prompt(self, prompt: str, user_profile: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        up = dict(user_profile or {})
        raw_low = str(prompt or "").lower()
        toks = normalize_token_set(prompt)
        min_len = self.params["min_token_len"]
        clean_toks = {t for t in toks if len(t) >= min_len}

        # 1. Intent mode scoring
        intent_scores: Dict[str, int] = {}
        intent_profiles = self.spec.get("intent_profiles") or {}
        for mode, cfg in intent_profiles.items():
            triggers = {str(t).lower() for t in (cfg.get("trigger_keywords") or [])}
            hits = len(clean_toks & triggers)
            if hits > 0:
                intent_scores[mode] = hits
        if up.get("intent_mode") and str(up["intent_mode"]) in intent_profiles:
            primary_intent = str(up["intent_mode"])
        elif intent_scores:
            primary_intent = sorted(intent_scores.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        else:
            primary_intent = "build_or_implement"
        active_intent_cfg = intent_profiles.get(primary_intent) or {}

        # 2. Problem -> Solution pair detection
        matched_pairs: List[Dict[str, Any]] = []
        expanded_solution_terms: Set[str] = set()
        for pair in self.spec.get("problem_solution_pairs") or []:
            p_terms = {str(t).lower() for t in (pair.get("problem_terms") or [])}
            overlap = clean_toks & p_terms
            if len(overlap) >= 1:
                s_terms = [str(t).lower() for t in (pair.get("solution_terms") or [])]
                matched_pairs.append({"id": pair["id"], "problem_hits": sorted(overlap), "solution_terms": s_terms})
                expanded_solution_terms.update(s_terms)

        # 3. Situation facet extraction (builds fail-closed FacetFilter)
        req_f: Dict[str, List[str]] = {}
        exc_f: Dict[str, List[str]] = {}
        pref_f: Dict[str, List[str]] = {}
        situations: List[str] = []
        for s_name, rule in (self.spec.get("situation_facet_rules") or {}).items():
            trigs = [str(t).lower() for t in (rule.get("triggers") or [])]
            if any(tr in raw_low for tr in trigs) or (s_name in (up.get("situations") or [])):
                situations.append(s_name)
                for k, vals in (rule.get("require") or {}).items():
                    req_f[k] = sorted(set(req_f.get(k, []) + list(vals)))
                for k, vals in (rule.get("exclude") or {}).items():
                    exc_f[k] = sorted(set(exc_f.get(k, []) + list(vals)))
                for k, vals in (rule.get("prefer") or {}).items():
                    pref_f[k] = sorted(set(pref_f.get(k, []) + list(vals)))

        # Merge explicit user facet preferences without loosening hard blocks
        for k, vals in (up.get("require_facets") or {}).items():
            req_f[k] = sorted(set(req_f.get(k, []) + list(vals)))
        for k, vals in (up.get("exclude_facets") or {}).items():
            exc_f[k] = sorted(set(exc_f.get(k, []) + list(vals)))
        for k, vals in (up.get("prefer_facets") or {}).items():
            pref_f[k] = sorted(set(pref_f.get(k, []) + list(vals)))

        # 4. Operating profile (jurisdictions, sector, stack)
        jurisdictions = [j for j in (self.spec.get("known_jurisdictions") or []) if j in raw_low]
        if up.get("jurisdiction"):
            j_up = str(up["jurisdiction"]).strip().lower()
            if j_up and j_up not in jurisdictions:
                jurisdictions.append(j_up)
        operating_sector = str(up.get("operating_sector") or "").strip().lower()
        stack_terms = sorted({str(x).strip().lower() for x in (up.get("stack") or []) if str(x).strip()})

        # 5. Prompt preferences
        prefs: List[str] = list(up.get("prompt_preferences") or [])
        for pref_name, keywords in (self.spec.get("prompt_preference_rules") or {}).items():
            if any(str(kw).lower() in raw_low for kw in keywords) and pref_name not in prefs:
                prefs.append(pref_name)

        return {
            "raw_prompt": prompt,
            "query_tokens": sorted(clean_toks),
            "intent_mode": primary_intent,
            "intent_scores": intent_scores,
            "preferred_kinds": list(active_intent_cfg.get("preferred_kinds") or []),
            "preferred_planes": list(active_intent_cfg.get("preferred_planes") or []),
            "problem_solution_pairs": matched_pairs,
            "expanded_solution_terms": sorted(expanded_solution_terms),
            "situations": situations,
            "facet_filter": {"require": req_f, "prefer": pref_f, "exclude": exc_f},
            "jurisdictions": jurisdictions,
            "operating_sector": operating_sector,
            "stack": stack_terms,
            "prompt_preferences": prefs,
        }


class ContextAwareMultiPlaneRetriever:
    """
    Ranks candidates across 5 strictly separated axes (relevance, reliability, confidence, novelty, applicability).
    Context & prompt preferences sharpen applicability and fail-closed facet eligibility, NEVER inflating confidence.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.params: Dict[str, int] = {
            k: max(int(ax["low"]), min(int(ax["high"]), int(ax["active"])))
            for k, ax in (self.spec.get("parameters") or {}).items()
        }
        self.profiler = PromptContextProfiler(grid_spec)
        self.high_novelty_kinds = set(self.spec.get("high_novelty_kinds") or [])

    @classmethod
    def from_file(cls, path: Path) -> "ContextAwareMultiPlaneRetriever":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def search_baseline_lexical(self, prompt: str, corpus: Sequence[Dict[str, Any]], top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """Uncontextualized lexical baseline for honest BEFORE vs AFTER ablation."""
        q_toks = normalize_token_set(prompt)
        limit = int(top_k or self.params["default_top_k"])
        scored = []
        for item in corpus:
            blob_toks = normalize_token_set(f"{item.get('title', '')} {item.get('text', '')}")
            hits = len(q_toks & blob_toks)
            scored.append((hits, str(item.get("id") or ""), item))
        scored.sort(key=lambda row: (-row[0], row[1]))
        return [item for _hits, _rid, item in scored[:limit]]

    def search_contextual(
        self,
        prompt: str,
        corpus: Sequence[Dict[str, Any]],
        user_profile: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        profile = self.profiler.profile_prompt(prompt, user_profile=user_profile)
        ff_raw = profile["facet_filter"]
        ff = FacetFilter(require=ff_raw["require"], prefer=ff_raw["prefer"], exclude=ff_raw["exclude"])
        q_toks = set(profile["query_tokens"])
        sol_toks = set(profile["expanded_solution_terms"])
        pref_kinds = set(profile["preferred_kinds"])
        jurisdictions = set(profile["jurisdictions"])
        stack_set = set(profile["stack"])
        sector = profile["operating_sector"]
        prefs = set(profile["prompt_preferences"])

        scale_max = self.params["score_scale_max"]
        w_sum = max(
            1,
            self.params["weight_relevance"]
            + self.params["weight_reliability"]
            + self.params["weight_confidence"]
            + self.params["weight_novelty"]
            + self.params["weight_applicability"],
        )

        ranked: List[Dict[str, Any]] = []
        filtered_out = 0
        for item in corpus:
            facets = dict(item.get("facets") or {})
            eligible, pref_hits, facet_reasons = ff.evaluate(facets)
            if not eligible:
                filtered_out += 1
                continue

            planes = dict(item.get("planes") or {})
            plane_blob = " ".join(str(v) for v in planes.values())
            full_blob = (
                f"{item.get('title', '')} {item.get('text', '')} {item.get('topic', '')} "
                f"{' '.join(str(x) for x in (item.get('labels') or []))} "
                f"{' '.join(str(x) for x in (item.get('asked_as') or []))} {plane_blob}"
            )
            item_toks = normalize_token_set(full_blob)
            item_low = full_blob.lower()

            # 1. Relevance (query token overlap)
            rel_hits = len(q_toks & item_toks)
            relevance = int(round((float(rel_hits) / float(max(1, len(q_toks)))) * float(scale_max))) if q_toks else 0

            # 2. Reliability (primary link + empirical outcome score if present; independent of user prefs)
            if "empirical_reliability" in item and item["empirical_reliability"] is not None:
                reliability = max(0, min(scale_max, int(round(float(item["empirical_reliability"])))))
            else:
                rel_base = self.params["default_reliability_floor"]
                if str(item.get("link") or "").startswith("https://"):
                    rel_base += self.params["primary_link_reliability_bonus"]
                reliability = min(scale_max, rel_base)

            # 3. Confidence (strictly factual evidence level on the item; NEVER inflated by prompt preferences)
            confidence = max(0, min(scale_max, int(item.get("level", self.params["default_reliability_floor"]))))

            # 4. Novelty (non-commodity delta)
            kind = str(item.get("kind") or "note").lower()
            novelty = self.params["novelty_high_kind_score"] if kind in self.high_novelty_kinds else self.params["novelty_standard_score"]
            if item.get("attributes") or item.get("example") or planes.get("typed_edge_contract"):
                novelty = min(scale_max, novelty + self.params["novelty_metric_bonus"])

            # 5. Applicability (intent + problem->solution + situation facets + jurisdiction/sector/stack + prompt prefs)
            app = self.params["base_applicability_floor"]
            why: List[str] = list(facet_reasons)
            if kind in pref_kinds:
                app += self.params["intent_match_bonus"]
                why.append(f"intent_kind_match:{kind}")
            sol_hits = len(sol_toks & item_toks)
            if sol_hits > 0:
                app += self.params["problem_solution_bonus"]
                why.append(f"problem_solution_match:{sol_hits}")
            if pref_hits > 0:
                app += pref_hits * self.params["situation_prefer_bonus"]
            if jurisdictions and any(j in item_low for j in jurisdictions):
                app += self.params["jurisdiction_match_bonus"]
                why.append("jurisdiction_match")
            if sector and sector in item_low:
                app += self.params["jurisdiction_match_bonus"]
                why.append(f"sector_match:{sector}")
            if stack_set and (stack_set & item_toks):
                app += self.params["preference_match_bonus"]
                why.append("stack_match")
            if "prefer_code_examples" in prefs and (kind == "code" or item.get("example") or planes.get("worked_io_example")):
                app += self.params["preference_match_bonus"]
                why.append("pref_code_example")
            if "prefer_primary_sources" in prefs and str(item.get("link") or "").startswith("https://"):
                app += self.params["preference_match_bonus"]
                why.append("pref_primary_source")
            if "prefer_concise_checklist" in prefs and (kind in ("protocol", "directory") or item.get("short")):
                app += self.params["preference_match_bonus"]
                why.append("pref_checklist")
            applicability = min(scale_max, app)

            composite = round(
                float(
                    relevance * self.params["weight_relevance"]
                    + reliability * self.params["weight_reliability"]
                    + confidence * self.params["weight_confidence"]
                    + novelty * self.params["weight_novelty"]
                    + applicability * self.params["weight_applicability"]
                )
                / float(w_sum),
                self.params["round_digits"],
            )
            ranked.append(
                {
                    "id": str(item.get("id") or ""),
                    "title": str(item.get("title") or ""),
                    "kind": kind,
                    "composite_score": composite,
                    "axes": {
                        "relevance": relevance,
                        "reliability": reliability,
                        "confidence": confidence,
                        "novelty": novelty,
                        "applicability": applicability,
                    },
                    "why_matched": why,
                    "item": item,
                }
            )

        ranked.sort(key=lambda r: (-float(r["composite_score"]), -int(r["axes"]["applicability"]), r["id"]))
        limit = int(top_k or self.params["default_top_k"])
        return {
            "profile": profile,
            "filtered_out_by_facets": filtered_out,
            "returned_count": min(limit, len(ranked)),
            "results": ranked[:limit],
        }


class TypedDagRouteSolver:
    """
    TAEDRI/Baltor bounded typed graph solutioner: composes a verified RouteIR chain/DAG from start_types
    to target_type over typed nodes, automatically synthesizing zero-eval field bridges when adjacent
    port schemas match via aliases/defaults, and minting a digest-bound replay receipt.
    """

    def __init__(self, grid_spec: Dict[str, Any], adapter_grid_spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.params: Dict[str, int] = {
            k: max(int(ax["low"]), min(int(ax["high"]), int(ax["active"])))
            for k, ax in (self.spec.get("parameters") or {}).items()
        }
        self.adapter_synth = DeterministicAdapterSynthesizer(adapter_grid_spec)

    def solve(
        self,
        start_types: Sequence[str],
        target_type: str,
        nodes: Sequence[Dict[str, Any]],
        schemas: Optional[Dict[str, Dict[str, Any]]] = None,
        adapter_aliases: Optional[Dict[str, Dict[str, List[str]]]] = None,
        catalog_epoch: str = "epoch-v1",
    ) -> Dict[str, Any]:
        schemas_map = dict(schemas or {})
        aliases_map = dict(adapter_aliases or {})
        start_set = frozenset(str(t) for t in start_types if str(t))
        target = str(target_type or "").strip()
        if not target:
            return {"solvable": False, "error": "missing_target_type"}
        if target in start_set:
            return {
                "solvable": True,
                "catalog_epoch": catalog_epoch,
                "steps": [],
                "adapters": [],
                "total_cost": 0,
                "route_digest": content_sha256({"epoch": catalog_epoch, "steps": []}, self.params["hash_prefix_len"]),
            }

        max_depth = self.params["max_route_depth"]
        max_states = self.params["max_route_states"]
        base_cost = self.params["node_base_cost"]
        adapter_cost = self.params["adapter_hop_cost"]

        # Bounded BFS over reachable type sets (guaranteed cycle-free: each node used at most once)
        queue = deque([(start_set, [], [], 0)])
        visited = {start_set}
        expanded = 0

        while queue and expanded < max_states:
            have_types, path_steps, path_adapters, cost = queue.popleft()
            expanded += 1
            if len(path_steps) >= max_depth:
                continue
            used_ids = {s["node_id"] for s in path_steps}

            for node in nodes:
                nid = str(node.get("node_id") or node.get("id") or "")
                if not nid or nid in used_ids:
                    continue
                req_in = [str(x) for x in (node.get("input_types") or []) if str(x)]
                out_t = str(node.get("output_type") or "")
                if not out_t or out_t in have_types:
                    continue

                step_adapters: List[Dict[str, Any]] = []
                satisfied = True
                for need_t in req_in:
                    if need_t in have_types:
                        continue
                    # Try synthesizing a deterministic zero-eval field adapter from any available schema
                    bridged = False
                    if need_t in schemas_map:
                        for avail_t in sorted(have_types):
                            if avail_t not in schemas_map:
                                continue
                            pair_key = f"{avail_t}->{need_t}"
                            raw_src = schemas_map[avail_t]
                            raw_dst = schemas_map[need_t]
                            src_obj = (
                                raw_src
                                if isinstance(raw_src, TypedObjectSchema)
                                else TypedObjectSchema(
                                    type_id=str(raw_src.get("type_id") or avail_t),
                                    required=dict(raw_src.get("required") or {}),
                                    optional=dict(raw_src.get("optional") or {}),
                                    defaults=dict(raw_src.get("defaults") or {}),
                                )
                            )
                            dst_obj = (
                                raw_dst
                                if isinstance(raw_dst, TypedObjectSchema)
                                else TypedObjectSchema(
                                    type_id=str(raw_dst.get("type_id") or need_t),
                                    required=dict(raw_dst.get("required") or {}),
                                    optional=dict(raw_dst.get("optional") or {}),
                                    defaults=dict(raw_dst.get("defaults") or {}),
                                )
                            )
                            res = self.adapter_synth.synthesize(
                                src_obj,
                                dst_obj,
                                aliases=aliases_map.get(pair_key),
                            )
                            if res.get("synthesizable"):
                                step_adapters.append(res)
                                bridged = True
                                break
                    if not bridged:
                        satisfied = False
                        break

                if not satisfied:
                    continue

                step_rec = {
                    "node_id": nid,
                    "title": str(node.get("title") or nid),
                    "input_types": req_in,
                    "output_type": out_t,
                    "cost": int(node.get("cost", base_cost)),
                }
                next_steps = path_steps + [step_rec]
                next_adapters = path_adapters + step_adapters
                next_cost = cost + step_rec["cost"] + (len(step_adapters) * adapter_cost)
                next_types = have_types | frozenset([out_t])

                if out_t == target:
                    route_payload = {
                        "catalog_epoch": catalog_epoch,
                        "start_types": sorted(start_set),
                        "target_type": target,
                        "steps": next_steps,
                        "adapter_ids": [a["adapter_id"] for a in next_adapters],
                    }
                    return {
                        "solvable": True,
                        "catalog_epoch": catalog_epoch,
                        "start_types": sorted(start_set),
                        "target_type": target,
                        "steps": next_steps,
                        "adapters": next_adapters,
                        "total_cost": next_cost,
                        "route_digest": content_sha256(route_payload, self.params["hash_prefix_len"]),
                    }

                if next_types not in visited:
                    visited.add(next_types)
                    queue.append((next_types, next_steps, next_adapters, next_cost))

        return {
            "solvable": False,
            "catalog_epoch": catalog_epoch,
            "start_types": sorted(start_set),
            "target_type": target,
            "states_explored": expanded,
            "error": "no_typed_route_found_within_bounds",
        }
