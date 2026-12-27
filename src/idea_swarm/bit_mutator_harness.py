"""Continuous bit diagnostic scorer, non-fabricating structural mutator/enricher, and POST /bits/add patch compiler."""

from __future__ import annotations

import copy
import datetime
import json
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .canonical import content_sha256, normalize_token_set
from .tracer import TraceRecorder

CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])")
ACRONYM_SPLIT_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9]+")
NUMBER_UNIT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|ms|s|sec|min|hr|hrs|mb|gb|tb|kb|usd|days?|months?|years?|fps|hz|stars?|downloads?)\b",
    re.IGNORECASE,
)
VERSION_RE = re.compile(r"(?:\bv\d+\.\d+(?:\.\d+)?\b|\b\d+\.\d+\.\d+\b)")
CURRENCY_RE = re.compile(r"\$\d[\d,]*(?:\.\d+)?")
URL_HOST_RE = re.compile(r"^https://([^/\s]+)", re.IGNORECASE)
LABEL_STOPWORDS = frozenset({"and", "for", "the", "with", "from", "that", "this", "into", "over", "per", "how", "use"})
BOILERPLATE_HINTS = (
    "comprehensive guide to",
    "everything you need to know",
    "in today's fast-paced world",
    "coming soon",
    "placeholder",
)


@dataclass
class BitDiagnosticReport:
    """7-dimension diagnostic audit for a knowledge bit."""

    bit_id: str
    total_score: int
    dimensions: Dict[str, int]
    deficits: List[str]
    commodity_flags: List[str]
    needs_mutation: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BitMutatorHarness:
    """
    Deterministic, grid-governed bit diagnostic & mutation harness.
    Evaluates any existing knowledge bit across 7 value dimensions, identifies exact structural deficits,
    synthesizes non-fabricating enrichments (asked_as queries, normalized aliases, extracted typed attributes,
    labels, sharper short summary, typed edge hints), and gates every mutation on strict score improvement
    or neutral-drift deficit reduction.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.params: Dict[str, int] = {}
        for key, axis in (self.spec.get("parameters") or {}).items():
            val = int(axis["active"])
            self.params[key] = max(int(axis["low"]), min(int(axis["high"]), val))

    @classmethod
    def from_file(cls, path: Path) -> "BitMutatorHarness":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get_param(self, key: str) -> int:
        return int(self.params[key])

    def _split_identifier_aliases(self, title: str) -> List[str]:
        aliases: List[str] = []
        seen = set()
        for raw_tok in title.split():
            cleaned = raw_tok.strip(".,:;()[]{}\"'")
            if not cleaned:
                continue
            has_hyphen = "-" in cleaned or "_" in cleaned
            has_camel = bool(CAMEL_SPLIT_RE.search(cleaned) or ACRONYM_SPLIT_RE.search(cleaned))
            if has_hyphen or has_camel:
                spaced = ACRONYM_SPLIT_RE.sub(r"\1 \2", cleaned)
                spaced = CAMEL_SPLIT_RE.sub(r"\1 \2", spaced)
                spaced = NON_ALNUM_RE.sub(" ", spaced).strip().lower()
                if spaced and spaced not in seen and spaced != cleaned.lower():
                    seen.add(spaced)
                    aliases.append(spaced)
                joined = NON_ALNUM_RE.sub("", cleaned).lower()
                if joined and joined not in seen and joined != spaced:
                    seen.add(joined)
                    aliases.append(joined)
        return aliases[: self.get_param("max_other_names_count")]

    def _extract_grounded_attributes(self, bit: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """Extract only concrete, verifiable metadata directly grounded in the bit's existing text/link."""
        existing = dict(bit.get("attributes") or {})
        text = f"{bit.get('title', '')} {bit.get('text', '')}"
        link = str(bit.get("link") or bit.get("source") or "")
        at_date = str(bit.get("at") or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"))

        m_host = URL_HOST_RE.match(link)
        if m_host and "primary_host" not in existing:
            host = m_host.group(1).lower().removeprefix("www.")
            existing["primary_host"] = {"value": host, "at": at_date}

        m_ver = VERSION_RE.search(text)
        if m_ver and "version" not in existing:
            existing["version"] = {"value": m_ver.group(0), "at": at_date}

        m_cur = CURRENCY_RE.search(text)
        if m_cur and "observed_price" not in existing:
            existing["observed_price"] = {"value": m_cur.group(0), "at": at_date}

        m_meas = NUMBER_UNIT_RE.search(text)
        if m_meas and "measured_metric" not in existing:
            existing["measured_metric"] = {"value": m_meas.group(0).strip(), "at": at_date}

        if bit.get("kind") and "record_kind" not in existing:
            existing["record_kind"] = {"value": str(bit["kind"]).lower(), "at": at_date}
        if bit.get("topic") and "topic_bucket" not in existing:
            existing["topic_bucket"] = {"value": str(bit["topic"]).lower(), "at": at_date}
        return existing

    def _synthesize_asked_as(self, bit: Dict[str, Any], aliases: List[str]) -> List[str]:
        existing = [str(x).strip() for x in (bit.get("asked_as") or []) if str(x).strip()]
        seen = {x.lower() for x in existing}
        title = str(bit.get("title") or "").strip()
        topic = str(bit.get("topic") or "reference").replace("-", " ").strip()
        kind = str(bit.get("kind") or "tool").replace("_", " ").replace("-", " ").strip()

        clean_title = NON_ALNUM_RE.sub(" ", CAMEL_SPLIT_RE.sub(r"\1 \2", title)).strip().lower()
        candidates = [
            f"how to use {clean_title}" if clean_title else "",
            f"{clean_title} {topic} reference" if clean_title else "",
            f"verified {kind} for {topic}",
        ]
        for al in aliases:
            candidates.append(f"{al} {topic} documentation")

        cap = self.get_param("max_asked_as_count")
        out = list(existing)
        for cand in candidates:
            norm = " ".join(cand.split()).strip()
            if norm and norm.lower() not in seen and len(out) < cap:
                seen.add(norm.lower())
                out.append(norm)
        return out

    def _synthesize_labels(self, bit: Dict[str, Any]) -> List[str]:
        existing = [str(x).strip().lower() for x in (bit.get("labels") or []) if str(x).strip()]
        seen = set(existing)
        min_len = self.get_param("min_token_len")
        cap = self.get_param("max_labels_count")
        tokens = sorted(normalize_token_set(f"{bit.get('title', '')} {bit.get('topic', '')} {bit.get('kind', '')}"))
        out = list(existing)
        for tok in tokens:
            if len(tok) >= min_len and tok not in LABEL_STOPWORDS and tok not in seen and len(out) < cap:
                seen.add(tok)
                out.append(tok)
        return out

    def diagnose(self, bit: Dict[str, Any]) -> BitDiagnosticReport:
        """Compute deterministic 7-dimension value score and pinpoint exact structural deficits."""
        bit_id = str(bit.get("id") or bit.get("key") or "unknown")
        title = str(bit.get("title") or "").strip()
        text = str(bit.get("text") or "").strip()
        link = str(bit.get("link") or bit.get("source") or "").strip()
        asked_as = [x for x in (bit.get("asked_as") or []) if str(x).strip()]
        other_names = [x for x in (bit.get("other_names") or []) if str(x).strip()]
        labels = [x for x in (bit.get("labels") or []) if str(x).strip()]
        attrs = bit.get("attributes") if isinstance(bit.get("attributes"), dict) else {}
        conns = bit.get("connections") if isinstance(bit.get("connections"), list) else []
        example = str(bit.get("example") or "").strip()
        short = str(bit.get("short") or "").strip()
        at_str = str(bit.get("at") or "").strip()

        blob = f"{title} {text}"
        blob_low = blob.lower()
        deficits: List[str] = []
        commodity_flags: List[str] = []

        for phrase in BOILERPLATE_HINTS:
            if phrase in blob_low:
                commodity_flags.append(f"boilerplate:{phrase}")

        half = self.get_param("half_divisor")
        third = self.get_param("third_divisor")

        # 1. Beyond search (non-commodity specifics: versions, numbers/units, pricing, links, examples)
        w_beyond = self.get_param("dim_weight_beyond_search")
        has_ver = bool(VERSION_RE.search(blob))
        has_num = bool(NUMBER_UNIT_RE.search(blob) or CURRENCY_RE.search(blob))
        beyond_score = 0
        if len(text) >= self.get_param("min_text_len"):
            beyond_score += w_beyond // half
        else:
            deficits.append("thin_description")
        if has_ver or has_num or example:
            beyond_score += w_beyond - (w_beyond // half)
        else:
            deficits.append("missing_concrete_metrics_or_version")
        if commodity_flags:
            beyond_score = beyond_score // half

        # 2. Definite (typed attributes & explicit concrete fields)
        w_def = self.get_param("dim_weight_definite")
        min_attrs = self.get_param("min_attributes_count")
        if len(attrs) >= min_attrs:
            def_score = w_def
        elif len(attrs) > 0:
            def_score = w_def // half
            deficits.append("insufficient_typed_attributes")
        else:
            def_score = 0
            deficits.append("missing_typed_attributes")

        # 3. Actionable (example or explicit operational steps/connections)
        w_act = self.get_param("dim_weight_actionable")
        act_score = 0
        if example:
            act_score += w_act // half
        else:
            deficits.append("missing_runnable_example")
        if conns or ("step" in blob_low or "command" in blob_low or "api" in blob_low or "install" in blob_low):
            act_score += w_act - (w_act // half)
        else:
            deficits.append("missing_typed_edges")

        # 4. Backed (primary https link)
        w_back = self.get_param("dim_weight_backed")
        if link.startswith("https://"):
            back_score = w_back
        else:
            back_score = 0
            deficits.append("missing_primary_https_link")

        # 5. Domain / operational fit (topic + kind + concise short summary)
        w_fit = self.get_param("dim_weight_domain_fit")
        fit_score = 0
        if bit.get("topic") and bit.get("kind"):
            fit_score += w_fit // half
        else:
            deficits.append("missing_topic_or_kind")
        if short:
            fit_score += w_fit - (w_fit // half)
        else:
            deficits.append("missing_short_summary")

        # 6. Fresh (valid ISO date present)
        w_fresh = self.get_param("dim_weight_fresh")
        if len(at_str) == len("YYYY-MM-DD") and "-" in at_str:
            fresh_score = w_fresh
        else:
            fresh_score = 0
            deficits.append("missing_iso_checked_date")

        # 7. Findable & rich (asked_as + other_names + labels)
        w_find = self.get_param("dim_weight_findable")
        find_parts = 0
        if len(asked_as) >= self.get_param("min_asked_as_count"):
            find_parts += 1
        else:
            deficits.append("missing_asked_as")
        if len(labels) >= self.get_param("min_labels_count"):
            find_parts += 1
        else:
            deficits.append("missing_labels")
        if other_names or not (any("-" in w or "_" in w for w in title.split())):
            find_parts += 1
        else:
            deficits.append("missing_other_names")
        find_score = (w_find * find_parts) // third

        dims = {
            "beyond_search": beyond_score,
            "definite": def_score,
            "actionable": act_score,
            "backed": back_score,
            "domain_fit": fit_score,
            "fresh": fresh_score,
            "findable_and_rich": find_score,
        }
        total = min(self.get_param("score_scale_max"), sum(dims.values()))
        needs_mut = (total < self.get_param("high_value_floor")) or (len(deficits) > 0)
        return BitDiagnosticReport(
            bit_id=bit_id,
            total_score=total,
            dimensions=dims,
            deficits=deficits,
            commodity_flags=commodity_flags,
            needs_mutation=needs_mut,
        )

    def mutate_and_enrich(self, bit: Dict[str, Any], tracer: Optional[TraceRecorder] = None) -> Dict[str, Any]:
        """
        Apply non-fabricating structural mutations to close diagnostic deficits.
        Emits a POST /bits/add compatible patch ONLY when score strictly rises or deficits strictly shrink.
        """
        t0 = time.monotonic()
        before = self.diagnose(bit)
        mutated = copy.deepcopy(bit)
        patch: Dict[str, Any] = {}

        # 1. Normalized aliases (hyphen/underscore/camelCase recall recovery)
        aliases = self._split_identifier_aliases(str(mutated.get("title") or ""))
        existing_names = [str(x) for x in (mutated.get("other_names") or []) if str(x).strip()]
        merged_names = list(existing_names)
        for al in aliases:
            if al not in merged_names and len(merged_names) < self.get_param("max_other_names_count"):
                merged_names.append(al)
        if len(merged_names) > len(existing_names):
            mutated["other_names"] = merged_names
            patch["other_names"] = merged_names

        # 2. Everyday-language asked_as phrases
        new_asked = self._synthesize_asked_as(mutated, aliases)
        if len(new_asked) > len(mutated.get("asked_as") or []):
            mutated["asked_as"] = new_asked
            patch["asked_as"] = new_asked

        # 3. Grounded typed attributes extracted strictly from existing text & URL
        old_attrs = dict(mutated.get("attributes") or {})
        new_attrs = self._extract_grounded_attributes(mutated)
        if len(new_attrs) > len(old_attrs):
            mutated["attributes"] = new_attrs
            patch["attributes"] = {k: v for k, v in new_attrs.items() if k not in old_attrs}

        # 4. Crisp short summary
        if not str(mutated.get("short") or "").strip():
            raw_text = str(mutated.get("text") or mutated.get("title") or "").strip()
            short_txt = " ".join(raw_text.split())[: self.get_param("short_summary_max_chars")].strip()
            if short_txt:
                mutated["short"] = short_txt
                patch["short"] = short_txt

        # 5. Normalized retrieval labels
        new_labels = self._synthesize_labels(mutated)
        if len(new_labels) > len(mutated.get("labels") or []):
            mutated["labels"] = new_labels
            patch["labels"] = new_labels

        # 6. ISO checked date if absent
        if not str(mutated.get("at") or "").strip():
            mutated["at"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")

        after = self.diagnose(mutated)
        improved = (after.total_score > before.total_score) or (
            after.total_score == before.total_score and len(after.deficits) < len(before.deficits)
        )
        verdict = "promoted" if (improved and bool(patch)) else "unchanged"
        result = {
            "bit_id": before.bit_id,
            "verdict": verdict,
            "before_score": before.total_score,
            "after_score": after.total_score,
            "score_delta": after.total_score - before.total_score,
            "deficits_closed": [d for d in before.deficits if d not in after.deficits],
            "remaining_deficits": after.deficits,
            "add_to_bit_patch": {"id": before.bit_id, **patch} if verdict == "promoted" else None,
            "mutated_bit": mutated if verdict == "promoted" else bit,
        }
        if tracer is not None:
            tracer.record_span(
                operation="bit_mutate_enrich",
                actor="bit_mutator_harness",
                input_payload={"bit_id": before.bit_id, "before_score": before.total_score},
                output_payload={"verdict": verdict, "after_score": after.total_score, "closed": result["deficits_closed"]},
                started_monotonic=t0,
                status="ok",
                verifier_verdict="pass" if verdict == "promoted" else "noop",
            )
        return result

    def batch_mutate(self, bits: List[Dict[str, Any]], tracer: Optional[TraceRecorder] = None) -> Dict[str, Any]:
        """Run diagnostic mutation across a collection of bits and emit aggregate metrics + SHA-256 receipt."""
        results = [self.mutate_and_enrich(b, tracer=tracer) for b in bits]
        promoted = [r for r in results if r["verdict"] == "promoted"]
        total_delta = sum(int(r["score_delta"]) for r in results)
        patches = [r["add_to_bit_patch"] for r in promoted if r["add_to_bit_patch"]]
        receipt = content_sha256(
            {
                "count": len(bits),
                "promoted": len(promoted),
                "total_delta": total_delta,
                "patch_ids": [p["id"] for p in patches],
            },
            self.get_param("hash_prefix_len"),
        )
        return {
            "scanned": len(bits),
            "promoted_count": len(promoted),
            "total_score_gain": total_delta,
            "mean_score_gain": round(total_delta / float(max(1, len(bits))), self.get_param("half_divisor")),
            "patches": patches,
            "results": results,
            "receipt_sha256": receipt,
        }
