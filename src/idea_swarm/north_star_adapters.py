"""TAEDRI North-Star runtime primitives: DeterministicAdapterSynthesizer, MultiResolutionANNIndex, BoundVerifier, and DeterministicQueryDecomposer."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .canonical import content_sha256, normalize_token_set

SPLIT_CLAUSE_RE = re.compile(r"\b(?:and|plus|versus|vs|compare|with|then)\b|[;,\n]+", re.IGNORECASE)


def _matches_kind(value: Any, kind: str) -> bool:
    if kind == "any":
        return True
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "object":
        return isinstance(value, dict)
    if kind == "array":
        return isinstance(value, list)
    return False


@dataclass(frozen=True)
class TypedObjectSchema:
    """Typed object schema contract for deterministic adapter synthesis."""

    type_id: str
    required: Dict[str, str]
    optional: Dict[str, str]
    defaults: Dict[str, Any]


class DeterministicAdapterSynthesizer:
    """
    Ported from TAEDRI north_star_runtime.py:
    Synthesizes ONLY auditable field-to-field mappings + typed defaults between two object schemas,
    proves the mapping against a schema-generated witness AND caller examples, and emits a SHA-256 receipt.
    Never generates or evaluates arbitrary code.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.params = {k: int(v["active"]) for k, v in (grid_spec.get("parameters") or {}).items()}

    def synthesize(
        self,
        source: TypedObjectSchema,
        target: TypedObjectSchema,
        aliases: Optional[Mapping[str, Sequence[str]]] = None,
        examples: Sequence[Tuple[Mapping[str, Any], Mapping[str, Any]]] = (),
    ) -> Dict[str, Any]:
        alias_map = aliases or {}
        src_fields = {**source.required, **source.optional}
        field_sources: Dict[str, str] = {}
        defaults: Dict[str, Any] = {}

        for t_name, t_kind in target.required.items():
            cands = (t_name, *tuple(alias_map.get(t_name, ())))
            chosen = next((c for c in cands if c in src_fields and src_fields[c] == t_kind), None)
            if chosen is not None:
                field_sources[t_name] = chosen
            elif t_name in target.defaults and _matches_kind(target.defaults[t_name], t_kind):
                defaults[t_name] = target.defaults[t_name]
            else:
                return {
                    "synthesizable": False,
                    "error": f"unmapped_required_field:{source.type_id}->{target.type_id}:{t_name}",
                }

        def apply_plan(obj: Mapping[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            for t_name, s_name in field_sources.items():
                out[t_name] = obj[s_name]
            for t_name, val in defaults.items():
                out[t_name] = copy.deepcopy(val)
            return out

        # Witness verification
        w_int = self.params["witness_int_val"]
        samples: Dict[str, Any] = {
            "string": "witness",
            "integer": w_int,
            "number": float(w_int),
            "boolean": True,
            "object": {},
            "array": [],
            "any": "witness",
        }
        witness = {k: samples[v] for k, v in source.required.items()}
        for s_name in field_sources.values():
            witness.setdefault(s_name, samples[src_fields[s_name]])
        witness_out = apply_plan(witness)
        for t_name, t_kind in target.required.items():
            if not _matches_kind(witness_out.get(t_name), t_kind):
                return {"synthesizable": False, "error": f"witness_type_mismatch:{t_name}"}

        # Caller example verification
        for idx, (inp, exp) in enumerate(examples):
            actual = apply_plan(inp)
            if actual != dict(exp):
                return {"synthesizable": False, "error": f"example_mismatch_at_{idx}", "actual": actual}

        basis = {
            "source_type": source.type_id,
            "target_type": target.type_id,
            "field_sources": dict(sorted(field_sources.items())),
            "defaults": dict(sorted(defaults.items())),
            "examples_passed": len(examples),
        }
        prefix = self.params["hash_prefix_len"]
        return {
            "synthesizable": True,
            "adapter_id": f"adapter-{content_sha256(basis, prefix)}",
            "source_type": source.type_id,
            "target_type": target.type_id,
            "field_sources": basis["field_sources"],
            "defaults": basis["defaults"],
            "witness_passed": True,
            "examples_passed": len(examples),
            "receipt_sha256": content_sha256({"schema": "taedri.deterministic-object-adapter/v1", **basis}, prefix),
        }


class MultiResolutionANNIndex:
    """
    Ported from TAEDRI north_star_runtime.py:
    Coarse SimHash LSH multi-table candidate generation followed by exact cosine reranking.
    Pure stdlib, deterministic, scales cleanly to large vector corpora.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.params = {k: int(v["active"]) for k, v in (grid_spec.get("parameters") or {}).items()}
        self._vectors: Dict[str, Tuple[float, ...]] = {}
        self._tables: List[Dict[int, List[str]]] = [{} for _ in range(self.params["lsh_num_tables"])]

    def _normalize(self, vec: Sequence[float]) -> Tuple[float, ...]:
        norm = math.sqrt(sum(float(x) * float(x) for x in vec))
        if norm <= 0.0:
            return tuple(0.0 for _ in vec)
        return tuple(float(x) / norm for x in vec)

    def _signature(self, vec: Tuple[float, ...], table_idx: int) -> int:
        bits = self.params["lsh_hash_bits"]
        pa = self.params["lsh_prime_a"]
        pb = self.params["lsh_prime_b"]
        mod = self.params["lsh_mod"]
        half_mod = self.params["lsh_half_mod"]
        sig = 0
        for b in range(bits):
            dot = 0.0
            for d_idx, val in enumerate(vec):
                raw = ((table_idx + 1) * pa + (b + 1) * pb + (d_idx + 1) * (pa + pb)) % mod
                sign = 1.0 if raw >= half_mod else -1.0
                dot += val * sign
            if dot >= 0.0:
                sig |= 1 << b
        return sig

    def upsert(self, item_id: str, vector: Sequence[float]) -> None:
        unit = self._normalize(vector)
        self._vectors[item_id] = unit
        for t_idx, table in enumerate(self._tables):
            bucket = self._signature(unit, t_idx)
            arr = table.setdefault(bucket, [])
            if item_id not in arr:
                arr.append(item_id)

    def search(self, query_vector: Sequence[float], top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        k = int(top_k if top_k is not None else self.params["ann_default_top_k"])
        q = self._normalize(query_vector)
        cands = set()
        for t_idx, table in enumerate(self._tables):
            bucket = self._signature(q, t_idx)
            cands.update(table.get(bucket) or [])
        # Fallback to full scan ONLY if LSH buckets were empty
        pool = list(cands) if cands else list(self._vectors.keys())
        digits = self.params["round_digits"]
        scored: List[Tuple[float, str]] = []
        for iid in pool:
            v = self._vectors[iid]
            cos = sum(a * b for a, b in zip(q, v))
            scored.append((cos, iid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [
            {"id": iid, "cosine": round(sc, digits), "lsh_candidate": iid in cands}
            for sc, iid in scored[:k]
        ]


class BoundVerifier:
    """
    Ported from TAEDRI north_star_runtime.py:
    Cryptographically binds a verifier callable to its bytecode/source identity so silently
    modified verifier logic cannot rubber-stamp a regression.
    """

    def __init__(self, verifier_id: str, fn: Callable[[Any], bool], grid_spec: Dict[str, Any]) -> None:
        self.verifier_id = verifier_id
        self.fn = fn
        self.params = {k: int(v["active"]) for k, v in (grid_spec.get("parameters") or {}).items()}
        self.bound_digest = self.compute_callable_digest(fn)

    def compute_callable_digest(self, fn: Callable[[Any], bool]) -> str:
        code = fn.__code__
        payload = {
            "name": code.co_name,
            "co_code_hex": code.co_code.hex(),
            "co_names": list(code.co_names),
            "co_varnames": list(code.co_varnames),
        }
        return content_sha256(payload, self.params["hash_prefix_len"])

    def verify(self, candidate: Any) -> Dict[str, Any]:
        current = self.compute_callable_digest(self.fn)
        identity_ok = current == self.bound_digest
        passed = bool(self.fn(candidate)) if identity_ok else False
        receipt = content_sha256(
            {
                "verifier_id": self.verifier_id,
                "bound_digest": self.bound_digest,
                "current_digest": current,
                "passed": passed,
            },
            self.params["hash_prefix_len"],
        )
        return {
            "verifier_id": self.verifier_id,
            "identity_intact": identity_ok,
            "passed": passed,
            "bound_digest": self.bound_digest,
            "receipt_sha256": receipt,
        }


class DeterministicQueryDecomposer:
    """
    Ported from TAEDRI north_star_runtime.py:
    Splits compound multi-clause agent questions into clean, deduplicated sub-queries before retrieval.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.params = {k: int(v["active"]) for k, v in (grid_spec.get("parameters") or {}).items()}

    def decompose(self, query: str) -> List[str]:
        raw_parts = [p.strip() for p in SPLIT_CLAUSE_RE.split(str(query or "")) if p.strip()]
        min_toks = self.params["min_subquery_tokens"]
        cap = self.params["max_subqueries"]
        out: List[str] = []
        seen = set()
        for part in raw_parts:
            toks = normalize_token_set(part)
            if len(toks) >= min_toks and part.lower() not in seen:
                seen.add(part.lower())
                out.append(part)
                if len(out) >= cap:
                    break
        if not out and str(query or "").strip():
            out.append(str(query).strip())
        return out
