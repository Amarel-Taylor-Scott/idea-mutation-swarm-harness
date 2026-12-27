"""Zero-dependency cryptographic execution trace recorder, JSONL/SQLite span store, and replay diff engine."""

from __future__ import annotations

import contextlib
import datetime
import json
import sqlite3
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .canonical import content_sha256


@dataclass
class TraceSpan:
    """Single deterministic execution span inside an agent or swarm trajectory."""

    trace_id: str
    span_id: str
    parent_span_id: str
    operation: str
    actor: str
    input_hash: str
    output_hash: str
    duration_ms: int
    status: str
    verifier_verdict: str
    metadata: Dict[str, Any]
    receipt_sha256: str
    created_utc: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TraceRecorder:
    """
    Append-only execution trace ledger writing both JSONL (streaming audit trail) and optional
    SQLite table spans so any agent run can be inspected, summarized, or deterministically diffed.
    """

    def __init__(
        self,
        trace_id: str,
        hash_prefix_len: int,
        ms_multiplier: int,
        jsonl_path: Optional[Path] = None,
        sqlite_path: Optional[Path] = None,
    ) -> None:
        self.trace_id = trace_id
        self.hash_prefix_len = int(hash_prefix_len)
        self.ms_multiplier = int(ms_multiplier)
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self.sqlite_path = Path(sqlite_path) if sqlite_path else None
        self.spans: List[TraceSpan] = []
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        if self.sqlite_path is not None:
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_sqlite()

    @contextlib.contextmanager
    def _connect_sqlite(self) -> Iterator[sqlite3.Connection]:
        assert self.sqlite_path is not None
        conn = sqlite3.connect(str(self.sqlite_path))
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_sqlite(self) -> None:
        with self._connect_sqlite() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS execution_traces (
                    span_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    parent_span_id TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    input_hash TEXT NOT NULL,
                    output_hash TEXT NOT NULL,
                    duration_ms INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    verifier_verdict TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    receipt_sha256 TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                );
                """
            )

    def record_span(
        self,
        operation: str,
        actor: str,
        input_payload: Any,
        output_payload: Any,
        started_monotonic: float,
        status: str = "ok",
        verifier_verdict: str = "pass",
        parent_span_id: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TraceSpan:
        in_hash = content_sha256(input_payload, self.hash_prefix_len)
        out_hash = content_sha256(output_payload, self.hash_prefix_len)
        dur_ms = max(0, int((time.monotonic() - started_monotonic) * float(self.ms_multiplier)))
        now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
        seq = len(self.spans)
        span_id = f"spn-{content_sha256({'t': self.trace_id, 'seq': seq, 'op': operation, 'in': in_hash}, self.hash_prefix_len)}"
        meta = dict(metadata or {})
        receipt = content_sha256(
            {
                "trace_id": self.trace_id,
                "span_id": span_id,
                "operation": operation,
                "actor": actor,
                "input_hash": in_hash,
                "output_hash": out_hash,
                "status": status,
                "verifier_verdict": verifier_verdict,
            },
            self.hash_prefix_len,
        )
        span = TraceSpan(
            trace_id=self.trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            operation=operation,
            actor=actor,
            input_hash=in_hash,
            output_hash=out_hash,
            duration_ms=dur_ms,
            status=status,
            verifier_verdict=verifier_verdict,
            metadata=meta,
            receipt_sha256=receipt,
            created_utc=now_utc,
        )
        self.spans.append(span)
        if self.jsonl_path is not None:
            with open(self.jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(span.to_dict(), ensure_ascii=False) + "\n")
        if self.sqlite_path is not None:
            with self._connect_sqlite() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO execution_traces
                    (span_id, trace_id, parent_span_id, operation, actor, input_hash, output_hash, duration_ms, status, verifier_verdict, metadata_json, receipt_sha256, created_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        span.span_id,
                        span.trace_id,
                        span.parent_span_id,
                        span.operation,
                        span.actor,
                        span.input_hash,
                        span.output_hash,
                        span.duration_ms,
                        span.status,
                        span.verifier_verdict,
                        json.dumps(span.metadata, ensure_ascii=False),
                        span.receipt_sha256,
                        span.created_utc,
                    ),
                )
        return span

    def summarize(self) -> Dict[str, Any]:
        by_op: Dict[str, int] = {}
        by_status: Dict[str, int] = {}
        by_verdict: Dict[str, int] = {}
        total_ms = 0
        for s in self.spans:
            by_op[s.operation] = by_op.get(s.operation, 0) + 1
            by_status[s.status] = by_status.get(s.status, 0) + 1
            by_verdict[s.verifier_verdict] = by_verdict.get(s.verifier_verdict, 0) + 1
            total_ms += s.duration_ms
        chain_hash = content_sha256([s.receipt_sha256 for s in self.spans], self.hash_prefix_len)
        return {
            "trace_id": self.trace_id,
            "span_count": len(self.spans),
            "total_duration_ms": total_ms,
            "by_operation": by_op,
            "by_status": by_status,
            "by_verdict": by_verdict,
            "trace_chain_sha256": chain_hash,
        }


def load_trace_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def diff_traces(baseline_spans: List[Dict[str, Any]], candidate_spans: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Deterministic replay diff comparing two execution trajectories step-by-step by (operation, input_hash, output_hash).
    Identifies exact first divergence point, status regressions, and output hash changes.
    """
    min_len = min(len(baseline_spans), len(candidate_spans))
    divergences: List[Dict[str, Any]] = []
    for idx in range(min_len):
        b = baseline_spans[idx]
        c = candidate_spans[idx]
        if (
            b.get("operation") != c.get("operation")
            or b.get("input_hash") != c.get("input_hash")
            or b.get("output_hash") != c.get("output_hash")
            or b.get("verifier_verdict") != c.get("verifier_verdict")
        ):
            divergences.append(
                {
                    "step_index": idx,
                    "baseline": {
                        "operation": b.get("operation"),
                        "input_hash": b.get("input_hash"),
                        "output_hash": b.get("output_hash"),
                        "verdict": b.get("verifier_verdict"),
                    },
                    "candidate": {
                        "operation": c.get("operation"),
                        "input_hash": c.get("input_hash"),
                        "output_hash": c.get("output_hash"),
                        "verdict": c.get("verifier_verdict"),
                    },
                }
            )
    len_mismatch = len(baseline_spans) != len(candidate_spans)
    return {
        "identical": (len(divergences) == 0) and (not len_mismatch),
        "baseline_len": len(baseline_spans),
        "candidate_len": len(candidate_spans),
        "divergence_count": len(divergences),
        "first_divergence": divergences[0] if divergences else None,
        "divergences": divergences,
    }
