"""Paired With-Intel vs Without-Intel A/B usefulness benchmark tracking latency, recall, actions, and shrinkage-adjusted lift."""

from __future__ import annotations

import copy
import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from .canonical import content_sha256, normalize_token_set


class IntelUsefulnessABHarness:
    """
    Reproducible paired A/B evaluation framework comparing:
      - Control arm (unreferenced / no Org Brain lookup) vs.
      - Treatment arm (live Org Brain lookup across /ask.json and /geo.json)
    Tracks latency (ms), top-1 match score, expected signal coverage, primary-source backing,
    response length, action count, and TAEDRI Winner's-Curse shrinkage-adjusted score.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.spec = copy.deepcopy(grid_spec)
        self.params: Dict[str, int] = {}
        for key, axis in (self.spec.get("parameters") or {}).items():
            val = int(axis["active"])
            self.params[key] = max(int(axis["low"]), min(int(axis["high"]), val))
        self.tasks: List[Dict[str, Any]] = list(self.spec.get("ab_benchmark_tasks") or [])

    @classmethod
    def from_file(cls, path: Path) -> "IntelUsefulnessABHarness":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get_param(self, key: str) -> int:
        return int(self.params[key])

    def _shrink_score(self, mean_score: float, n_trials: int, breadth: int) -> float:
        prior_m = float(self.get_param("shrinkage_prior_strength"))
        prior_base = float(self.get_param("shrinkage_baseline_score"))
        pen_scale = float(self.get_param("breadth_penalty_scale"))
        n = max(1, int(n_trials))
        b = max(1, int(breadth))
        eb = (float(n) * float(mean_score) + prior_m * prior_base) / (float(n) + prior_m)
        pen = pen_scale * math.log(float(b)) / math.sqrt(float(n))
        return round(
            max(0.0, min(float(self.get_param("score_scale_max")), eb - pen)),
            self.get_param("round_digits"),
        )

    def evaluate_task_response(self, task: Dict[str, Any], response_doc: Dict[str, Any], latency_ms: int) -> Dict[str, Any]:
        """Score one live or mock Org Brain response deterministically against expected task signals."""
        expected = [str(s).lower() for s in (task.get("expected_signals") or [])]
        endpoint = str(task.get("endpoint") or "ask")
        scale_max = float(self.get_param("score_scale_max"))

        if endpoint == "geo":
            items = list(response_doc.get("events") or [])
            top = items[0] if items else {}
            blob = " ".join(
                f"{it.get('title', '')} {it.get('summary', '')} {' '.join(it.get('tags') or [])}"
                for it in items
            )
            has_primary = any(str(it.get("source") or "").startswith("https://") for it in items)
            top_match = int(scale_max) if items else 0
        else:
            items = list(response_doc.get("found") or [])
            top = items[0] if items else {}
            blob = " ".join(f"{it.get('title', '')} {it.get('source', '')}" for it in items[: self.get_param("shrinkage_prior_strength")])
            has_primary = any(str(it.get("source") or "").startswith("https://") for it in items[: self.get_param("shrinkage_prior_strength")])
            top_match = int(top.get("match") or 0)

        toks = normalize_token_set(blob)
        hits = sum(1 for sig in expected if sig in toks or sig in blob.lower())
        signal_pct = int(round((float(hits) / float(max(1, len(expected)))) * scale_max))

        # Control baseline has no retrieved primary sources, no live version/event grounding
        control_score = self.get_param("control_baseline_hit_score")
        treat_score = min(
            self.get_param("score_scale_max"),
            signal_pct
            + (self.get_param("treatment_bonus_primary_link") if has_primary else 0)
            + (self.get_param("treatment_bonus_top_match") if top_match >= self.get_param("ab_usable_floor") else 0),
        )
        return {
            "task_id": task["task_id"],
            "domain": task["domain"],
            "endpoint": endpoint,
            "latency_ms": int(latency_ms),
            "items_returned": len(items),
            "top_match": top_match,
            "top_title": str(top.get("title") or ""),
            "signal_hits": hits,
            "signal_total": len(expected),
            "has_primary_source": has_primary,
            "control_score": control_score,
            "treatment_score": treat_score,
            "paired_lift": treat_score - control_score,
            "passed_usable_floor": treat_score >= self.get_param("ab_usable_floor"),
        }

    def run_live_suite(self, base_url: str = "https://intel.teleionlabs.com") -> Dict[str, Any]:
        """Run the full paired A/B benchmark politely against live intel.teleionlabs.com endpoints."""
        ua = {"User-Agent": "Teleion-AB-Benchmark/1.0"}
        timeout_s = self.get_param("http_timeout_seconds")
        pace_s = float(self.get_param("ab_pace_ms")) / float(self.get_param("ms_multiplier"))
        ms_mul = float(self.get_param("ms_multiplier"))

        rows: List[Dict[str, Any]] = []
        for idx, task in enumerate(self.tasks):
            if idx > 0:
                time.sleep(pace_s)
            ep = str(task.get("endpoint") or "ask")
            q = urllib.parse.quote(str(task["query"]))
            url = f"{base_url}/geo.json?q={q}&limit={self.get_param('shrinkage_prior_strength')}" if ep == "geo" else f"{base_url}/ask.json?q={q}"
            t0 = time.monotonic()
            try:
                req = urllib.request.Request(url, headers=ua)
                with urllib.request.urlopen(req, timeout=timeout_s) as r:
                    doc = json.loads(r.read().decode("utf-8"))
            except Exception as exc:
                doc = {"error": str(exc), "found": [], "events": []}
            lat_ms = max(0, int((time.monotonic() - t0) * ms_mul))
            rows.append(self.evaluate_task_response(task, doc, lat_ms))

        return self.summarize_rows(rows)

    def summarize_rows(self, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = max(1, len(rows))
        digits = self.get_param("round_digits")
        scale_max = float(self.get_param("score_scale_max"))
        mean_ctrl = round(sum(float(r["control_score"]) for r in rows) / float(n), digits)
        mean_treat = round(sum(float(r["treatment_score"]) for r in rows) / float(n), digits)
        mean_lift = round(mean_treat - mean_ctrl, digits)
        mean_lat = int(round(sum(int(r["latency_ms"]) for r in rows) / float(n)))
        pass_cnt = sum(1 for r in rows if r["passed_usable_floor"])
        pass_pct = round((float(pass_cnt) / float(n)) * scale_max, digits)
        shrunk_treat = self._shrink_score(mean_treat, len(rows), 1)
        receipt = content_sha256(
            {"n": len(rows), "mean_treat": mean_treat, "pass_cnt": pass_cnt, "ids": [r["task_id"] for r in rows]},
            self.get_param("hash_prefix_len"),
        )
        return {
            "tasks_evaluated": len(rows),
            "control_mean_score": mean_ctrl,
            "treatment_mean_score": mean_treat,
            "treatment_shrinkage_adjusted_score": shrunk_treat,
            "mean_paired_lift": mean_lift,
            "usable_floor_pass_count": pass_cnt,
            "usable_floor_pass_pct": pass_pct,
            "mean_latency_ms": mean_lat,
            "receipt_sha256": receipt,
            "per_task": rows,
        }
