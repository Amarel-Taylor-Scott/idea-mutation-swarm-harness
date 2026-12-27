"""Tests for execution tracing, deterministic trace diffing, and protocol/checklist index."""

from __future__ import annotations

import time
from pathlib import Path

from idea_swarm.cli import main as cli_main
from idea_swarm.protocol_index import ProtocolIndex
from idea_swarm.tracer import TraceRecorder, diff_traces, load_trace_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTO_GRID = REPO_ROOT / "config" / "search_protocols_and_checklists_grid.json"


def test_trace_recorder_and_deterministic_replay_diff(tmp_path: Path) -> None:
    pidx = ProtocolIndex.from_file(PROTO_GRID)
    hlen = pidx.get_param("trace_hash_prefix_len")
    ms_mult = pidx.get_param("ms_multiplier")

    j1 = tmp_path / "run1.jsonl"
    j2 = tmp_path / "run2.jsonl"
    j3 = tmp_path / "run3_drift.jsonl"
    db1 = tmp_path / "traces.sqlite"

    r1 = TraceRecorder("trace-1", hlen, ms_mult, jsonl_path=j1, sqlite_path=db1)
    r2 = TraceRecorder("trace-2", hlen, ms_mult, jsonl_path=j2)
    r3 = TraceRecorder("trace-3", hlen, ms_mult, jsonl_path=j3)

    t0 = time.monotonic()
    r1.record_span("search_intel", "scout-0", {"q": "game feel"}, {"hits": 30}, t0, verifier_verdict="pass")
    r1.record_span("mutate_idea", "mutator-0", {"seed": "s1"}, {"depth": 3}, t0, verifier_verdict="pass")

    r2.record_span("search_intel", "scout-0", {"q": "game feel"}, {"hits": 30}, t0, verifier_verdict="pass")
    r2.record_span("mutate_idea", "mutator-0", {"seed": "s1"}, {"depth": 3}, t0, verifier_verdict="pass")

    r3.record_span("search_intel", "scout-0", {"q": "game feel"}, {"hits": 30}, t0, verifier_verdict="pass")
    r3.record_span("mutate_idea", "mutator-0", {"seed": "s1"}, {"depth": 1}, t0, verifier_verdict="fail")

    d_same = diff_traces(load_trace_jsonl(j1), load_trace_jsonl(j2))
    assert d_same["identical"] is True
    assert d_same["divergence_count"] == 0

    d_drift = diff_traces(load_trace_jsonl(j1), load_trace_jsonl(j3))
    assert d_drift["identical"] is False
    assert d_drift["divergence_count"] == 1
    assert d_drift["first_divergence"]["step_index"] == 1
    assert r1.summarize()["span_count"] == 2


def test_protocol_index_search_and_export(tmp_path: Path) -> None:
    pidx = ProtocolIndex.from_file(PROTO_GRID)
    assert len(pidx.list_protocols()) >= 5
    assert len(pidx.list_meta_harnesses()) >= 4
    assert len(pidx.list_checklists()) >= 4

    hits = pidx.search("gitlab pypi huggingface multi-forge")
    assert hits and hits[0]["id"] == "protocol-s2-multi-forge-discovery"

    out_jsonl = tmp_path / "protocols.jsonl"
    cnt = pidx.export_intel_bits("https://github.com/Amarel-Taylor-Scott/idea-mutation-swarm-harness", out_jsonl)
    assert cnt == 13
    assert out_jsonl.is_file()


def test_cli_protocols_command() -> None:
    assert cli_main(["protocols", "--query", "neutral-drift"]) == 0
