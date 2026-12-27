"""Deterministic canonical JSON hashing and anti-inflation evidence deduplication."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, Iterable, List, Tuple


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize payload into deterministic sorted-key UTF-8 JSON bytes."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def content_sha256(payload: Any, prefix_len: int) -> str:
    """Compute canonical SHA-256 hex digest truncated cleanly to grid-configured prefix_len."""
    digest = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    if prefix_len <= 0 or prefix_len >= len(digest):
        return digest
    return digest[:prefix_len]


def normalize_token_set(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens for deterministic lexical overlap checks."""
    return {tok for tok in re.findall(r"[a-z0-9_]+", str(text or "").lower()) if len(tok) > 1}


def evidence_fingerprint(record: Dict[str, Any], prefix_len: int) -> str:
    """
    Fingerprint the underlying measurement/source rather than the reporter identity.
    Two different workers repeating the same measurement produce the exact same fingerprint,
    preventing synthetic confidence inflation.
    """
    core = {
        "source_uri": str(record.get("source_uri") or "").strip().lower(),
        "metric_key": str(record.get("metric_key") or "").strip().lower(),
        "measured_value": str(record.get("measured_value") or "").strip().lower(),
        "claim_norm": " ".join(sorted(normalize_token_set(str(record.get("claim") or "")))),
    }
    return content_sha256(core, prefix_len)


def deduplicate_evidence(
    evidence_items: Iterable[Dict[str, Any]],
    prefix_len: int,
    anti_inflation_enabled: bool,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Deduplicate evidence records by underlying source/measurement fingerprint.
    Returns (unique_records, duplicate_count).
    """
    unique: List[Dict[str, Any]] = []
    seen: set[str] = set()
    duplicates = 0
    for item in evidence_items:
        fp = evidence_fingerprint(item, prefix_len)
        if anti_inflation_enabled and fp in seen:
            duplicates += 1
            continue
        seen.add(fp)
        enriched = dict(item)
        enriched["fingerprint"] = fp
        unique.append(enriched)
    return unique, duplicates
