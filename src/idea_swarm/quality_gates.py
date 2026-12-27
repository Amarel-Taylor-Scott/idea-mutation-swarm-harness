"""Mechanical engineering quality gates: TraceToRegressionCompiler, MutationKillVerifier, and ResourceLeakGuard."""

from __future__ import annotations

import copy
import datetime
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .canonical import content_sha256

SECRET_PATTERNS = (
    re.compile(r"\b(?:sk|tl_live|ghp|gho|AKIA)[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"/home/[a-zA-Z0-9_.-]+/"),
)


class TraceToRegressionCompiler:
    """
    Converts failed or low-confidence TraceRecorder spans into redacted, permanent regression
    test fixtures so solved production bugs or search misses can never regress silently.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.params = {k: int(v["active"]) for k, v in (grid_spec.get("parameters") or {}).items()}

    def _redact(self, text: str) -> str:
        out = str(text or "")
        for rx in SECRET_PATTERNS:
            out = rx.sub("[REDACTED]", out)
        return out

    def compile_fixtures(self, spans: List[Dict[str, Any]], out_path: Optional[Path] = None) -> Dict[str, Any]:
        """Extract every non-passing span into a deduplicated, redacted regression fixture pack."""
        prefix = self.params["hash_prefix_len"]
        fixtures: List[Dict[str, Any]] = []
        seen = set()
        for sp in spans:
            verdict = str(sp.get("verifier_verdict") or "pass").lower()
            status = str(sp.get("status") or "ok").lower()
            if verdict == "pass" and status == "ok":
                continue
            op = self._redact(str(sp.get("operation") or "unknown"))
            in_hash = str(sp.get("input_hash") or "")
            out_hash = str(sp.get("output_hash") or "")
            fid = f"reg-{content_sha256({'op': op, 'in': in_hash, 'verdict': verdict}, prefix)}"
            if fid in seen:
                continue
            seen.add(fid)
            meta = {str(k): self._redact(str(v)) for k, v in (sp.get("metadata") or {}).items()}
            fixtures.append(
                {
                    "fixture_id": fid,
                    "operation": op,
                    "actor": self._redact(str(sp.get("actor") or "agent")),
                    "input_hash": in_hash,
                    "failed_output_hash": out_hash,
                    "observed_status": status,
                    "observed_verdict": verdict,
                    "redacted_metadata": meta,
                    "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }
            )
        receipt = content_sha256({"fixtures": [f["fixture_id"] for f in fixtures]}, prefix)
        report = {
            "spans_inspected": len(spans),
            "regression_fixtures_compiled": len(fixtures),
            "fixtures": fixtures,
            "receipt_sha256": receipt,
        }
        if out_path is not None:
            out_path = Path(out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        return report


class MutationKillVerifier:
    """
    Ported from TAEDRI primitive_build_queue.py mutation-gated publication discipline:
    Verifies that a test suite passes on the healthy target callable AND FAILS (kills) every
    injected broken mutant. Fails closed if mutation_kill_pct < min_mutation_kill_pct.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.params = {k: int(v["active"]) for k, v in (grid_spec.get("parameters") or {}).items()}

    def run_gate(
        self,
        healthy_fn: Callable[..., Any],
        mutants: List[Tuple[str, Callable[..., Any]]],
        verifier_suite: Callable[[Callable[..., Any]], bool],
    ) -> Dict[str, Any]:
        healthy_ok = False
        try:
            healthy_ok = bool(verifier_suite(healthy_fn))
        except Exception:
            healthy_ok = False

        killed = 0
        survived: List[str] = []
        for name, mutant_fn in mutants:
            try:
                mutant_passed = bool(verifier_suite(mutant_fn))
            except Exception:
                mutant_passed = False
            if not mutant_passed:
                killed += 1
            else:
                survived.append(name)

        total_m = max(1, len(mutants))
        scale_max = float(self.params["score_scale_max"])
        digits = self.params["round_digits"]
        kill_pct = round((float(killed) / float(total_m)) * scale_max, digits) if mutants else 0.0
        min_req = float(self.params["min_mutation_kill_pct"])
        gate_passed = healthy_ok and (kill_pct >= min_req) and len(mutants) > 0
        receipt = content_sha256(
            {"healthy_ok": healthy_ok, "killed": killed, "total": len(mutants), "survived": survived},
            self.params["hash_prefix_len"],
        )
        return {
            "gate_passed": gate_passed,
            "healthy_suite_passed": healthy_ok,
            "mutants_tested": len(mutants),
            "mutants_killed": killed,
            "mutants_survived": survived,
            "mutation_kill_pct": kill_pct,
            "min_required_kill_pct": min_req,
            "receipt_sha256": receipt,
        }


class ResourceLeakGuard:
    """
    Measures open file-descriptor delta around a workload callable on POSIX systems to mechanically
    catch unclosed SQLite connections, sockets, or temporary file handles before production release.
    """

    def __init__(self, grid_spec: Dict[str, Any]) -> None:
        self.params = {k: int(v["active"]) for k, v in (grid_spec.get("parameters") or {}).items()}

    def _count_open_fds(self) -> int:
        fd_dir = Path("/proc/self/fd")
        if fd_dir.exists():
            try:
                return len(list(fd_dir.iterdir()))
            except OSError:
                return 0
        return 0

    def audit_callable(self, fn: Callable[[], Any]) -> Dict[str, Any]:
        before = self._count_open_fds()
        fn()
        after = self._count_open_fds()
        delta = max(0, after - before)
        max_allowed = self.params["max_fd_leak_delta"]
        return {
            "fds_before": before,
            "fds_after": after,
            "fd_delta": delta,
            "max_allowed_delta": max_allowed,
            "leak_free": delta <= max_allowed,
        }
