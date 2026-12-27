"""SQLite WAL-backed crash-resilient persistent multi-worker swarm runtime."""

from __future__ import annotations

import contextlib
import datetime
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .archive import IdeaNode, MapElitesArchive
from .canonical import content_sha256
from .grid_runtime import NodeGridRuntime
from .mutator import IdeaMutator
from .scenario_engine import ScenarioSimulator


class PersistentSwarmRuntime:
    """
    Durable, crash-proof, warm/cold-restartable persistent agent swarm runtime backed by SQLite WAL.
    Provides:
      - Atomic task leases with TTL expiry and automatic stale-lease cold-crash reclamation
      - Idempotent enqueue keys preventing duplicate side effects across retries/restarts
      - Dead-letter queue isolation when max_task_attempts is exceeded
      - Bilateral worker message board for swarm coordination
      - Persistent archive snapshots & canonical SHA-256 receipts
    """

    def __init__(self, db_path: Path, grid: NodeGridRuntime) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.grid = grid
        self.mutator = IdeaMutator(grid)
        self.simulator = ScenarioSimulator(grid)
        self.archive = MapElitesArchive(grid)
        self._init_db()
        self._load_archive_from_db()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=float(self.grid.get("sqlite_busy_timeout_ms")) / float(self.grid.get("confidence_scale_max")))
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute(f"PRAGMA busy_timeout={int(self.grid.get('sqlite_busy_timeout_ms'))};")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS swarm_tasks (
                    task_id TEXT PRIMARY KEY,
                    idempotency_key TEXT UNIQUE NOT NULL,
                    task_type TEXT NOT NULL,
                    role TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    lease_owner TEXT,
                    lease_expires_epoch REAL,
                    last_error TEXT,
                    result_receipt TEXT,
                    created_utc TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS swarm_nodes (
                    node_id TEXT PRIMARY KEY,
                    node_json TEXT NOT NULL,
                    receipt_hash TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS swarm_messages (
                    msg_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sender_worker TEXT NOT NULL,
                    recipient_role TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    body_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS swarm_workers (
                    worker_id TEXT PRIMARY KEY,
                    role TEXT NOT NULL,
                    state TEXT NOT NULL,
                    last_heartbeat_epoch REAL NOT NULL,
                    tasks_completed INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS swarm_rounds (
                    round_index INTEGER PRIMARY KEY,
                    tasks_scheduled INTEGER NOT NULL,
                    scheduled_utc TEXT NOT NULL
                );
                """
            )

    def _now_utc(self) -> str:
        return datetime.datetime.now(datetime.timezone.utc).isoformat()

    def _load_archive_from_db(self) -> None:
        with self._connect() as conn:
            rows = conn.execute("SELECT node_json FROM swarm_nodes ORDER BY created_utc ASC").fetchall()
        for row in rows:
            data = json.loads(row["node_json"])
            node = IdeaNode(**data)
            self.archive.insert(node)

    def persist_node(self, node: IdeaNode) -> bool:
        promoted = self.archive.insert(node)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO swarm_nodes (node_id, node_json, receipt_hash, created_utc)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    node_json=excluded.node_json,
                    receipt_hash=excluded.receipt_hash
                """,
                (node.node_id, json.dumps(node.to_dict(), ensure_ascii=False), node.receipt_hash, self._now_utc()),
            )
        return promoted

    def post_message(self, sender_worker: str, recipient_role: str, topic: str, body: Dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO swarm_messages (sender_worker, recipient_role, topic, body_json, created_utc) VALUES (?, ?, ?, ?, ?)",
                (sender_worker, recipient_role, topic, json.dumps(body, ensure_ascii=False), self._now_utc()),
            )

    def read_messages(self, recipient_role: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if recipient_role:
                rows = conn.execute(
                    "SELECT * FROM swarm_messages WHERE recipient_role IN (?, 'all') ORDER BY msg_id ASC",
                    (recipient_role,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM swarm_messages ORDER BY msg_id ASC").fetchall()
        return [
            {
                "msg_id": r["msg_id"],
                "sender_worker": r["sender_worker"],
                "recipient_role": r["recipient_role"],
                "topic": r["topic"],
                "body": json.loads(r["body_json"]),
                "created_utc": r["created_utc"],
            }
            for r in rows
        ]

    def enqueue_task(self, task_type: str, role: str, payload: Dict[str, Any], idempotency_key: str) -> str:
        prefix_len = int(self.grid.get("receipt_hash_prefix_len"))
        task_id = f"tsk-{content_sha256({'k': idempotency_key}, prefix_len)}"
        now = self._now_utc()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO swarm_tasks
                (task_id, idempotency_key, task_type, role, payload_json, status, attempts, created_utc, updated_utc)
                VALUES (?, ?, ?, ?, ?, 'pending', 0, ?, ?)
                """,
                (task_id, idempotency_key, task_type, role, json.dumps(payload, ensure_ascii=False), now, now),
            )
        return task_id

    def recover_stale_leases(self, now_epoch: Optional[float] = None) -> Dict[str, int]:
        """
        Cold-restart and crash recovery routine:
        Reclaims any 'running' task whose lease TTL expired, returning it to 'pending'
        (or routing it to 'dead_letter' if max_task_attempts is reached).
        """
        now_ep = float(now_epoch if now_epoch is not None else time.time())
        max_attempts = int(self.grid.get("max_task_attempts"))
        now_iso = self._now_utc()
        reclaimed = 0
        dead_lettered = 0
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT task_id, attempts FROM swarm_tasks WHERE status='running' AND lease_expires_epoch <= ?",
                (now_ep,),
            ).fetchall()
            for r in rows:
                if int(r["attempts"]) >= max_attempts:
                    conn.execute(
                        "UPDATE swarm_tasks SET status='dead_letter', lease_owner=NULL, last_error='lease_expired_max_attempts', updated_utc=? WHERE task_id=?",
                        (now_iso, r["task_id"]),
                    )
                    dead_lettered += 1
                else:
                    conn.execute(
                        "UPDATE swarm_tasks SET status='pending', lease_owner=NULL, lease_expires_epoch=NULL, last_error='reclaimed_after_cold_crash', updated_utc=? WHERE task_id=?",
                        (now_iso, r["task_id"]),
                    )
                    reclaimed += 1
        return {"reclaimed": reclaimed, "dead_lettered": dead_lettered}

    def lease_next_task(self, worker_id: str, role: str, now_epoch: Optional[float] = None) -> Optional[Dict[str, Any]]:
        now_ep = float(now_epoch if now_epoch is not None else time.time())
        ttl = float(self.grid.get("lease_ttl_seconds"))
        now_iso = self._now_utc()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO swarm_workers (worker_id, role, state, last_heartbeat_epoch, tasks_completed)
                VALUES (?, ?, 'active', ?, 0)
                ON CONFLICT(worker_id) DO UPDATE SET state='active', last_heartbeat_epoch=excluded.last_heartbeat_epoch
                """,
                (worker_id, role, now_ep),
            )
            row = conn.execute(
                """
                SELECT task_id, task_type, role, payload_json, attempts
                FROM swarm_tasks
                WHERE status='pending' AND (role=? OR ?='any')
                ORDER BY created_utc ASC
                LIMIT 1
                """,
                (role, role),
            ).fetchone()
            if row is None:
                return None
            cur = conn.execute(
                """
                UPDATE swarm_tasks
                SET status='running', attempts=attempts+1, lease_owner=?, lease_expires_epoch=?, updated_utc=?
                WHERE task_id=? AND status='pending'
                """,
                (worker_id, now_ep + ttl, now_iso, row["task_id"]),
            )
            if cur.rowcount == 0:
                return None
            return {
                "task_id": row["task_id"],
                "task_type": row["task_type"],
                "role": row["role"],
                "payload": json.loads(row["payload_json"]),
                "attempts": int(row["attempts"]) + 1,
            }

    def complete_task(self, task_id: str, worker_id: str, receipt_hash: str) -> None:
        now_iso = self._now_utc()
        with self._connect() as conn:
            conn.execute(
                "UPDATE swarm_tasks SET status='done', lease_owner=NULL, lease_expires_epoch=NULL, result_receipt=?, updated_utc=? WHERE task_id=?",
                (receipt_hash, now_iso, task_id),
            )
            conn.execute(
                "UPDATE swarm_workers SET tasks_completed=tasks_completed+1, last_heartbeat_epoch=? WHERE worker_id=?",
                (time.time(), worker_id),
            )

    def fail_task(self, task_id: str, error_msg: str) -> str:
        max_attempts = int(self.grid.get("max_task_attempts"))
        now_iso = self._now_utc()
        with self._connect() as conn:
            row = conn.execute("SELECT attempts FROM swarm_tasks WHERE task_id=?", (task_id,)).fetchone()
            attempts = int(row["attempts"]) if row else max_attempts
            new_status = "dead_letter" if attempts >= max_attempts else "pending"
            conn.execute(
                "UPDATE swarm_tasks SET status=?, lease_owner=NULL, lease_expires_epoch=NULL, last_error=?, updated_utc=? WHERE task_id=?",
                (new_status, error_msg, now_iso, task_id),
            )
        return new_status

    def ingest_seeds(self, seeds: List[Dict[str, Any]]) -> List[IdeaNode]:
        """Insert and evaluate seed ideas into the persistent MAP-Elites archive."""
        ingested: List[IdeaNode] = []
        prefix_len = int(self.grid.get("receipt_hash_prefix_len"))
        for idx, item in enumerate(seeds):
            nid = str(item.get("node_id") or f"seed-{content_sha256({'t': item.get('title', ''), 'i': idx}, prefix_len)}")
            node = IdeaNode(
                node_id=nid,
                title=str(item["title"]),
                thesis=str(item["thesis"]),
                depth_rung=int(item.get("depth_rung", 0)),
                controls=list(item.get("controls") or []),
                components=list(item.get("components") or []),
                verification_gates=list(item.get("verification_gates") or []),
                evidence=list(item.get("evidence") or []),
                tags=list(item.get("tags") or []),
            )
            self.simulator.evaluate(node, list(self.archive.all_nodes.values()))
            self.persist_node(node)
            ingested.append(node)
        self.post_message("scout_ingestor-0", "idea_mutator", "seeds_ready", {"count": len(ingested)})
        return ingested

    def schedule_mutation_round(self, round_index: int) -> int:
        """Schedule a full grid-configured round idempotently (re-scheduling an already persisted round is a safe no-op)."""
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT round_index FROM swarm_rounds WHERE round_index=?",
                (int(round_index),),
            ).fetchone()
            if existing is not None:
                return 0
        ops = [op["id"] for op in self.grid.operators()]
        muts_per_seed = int(self.grid.get("mutations_per_seed"))
        parents = self.archive.select_parents(limit=max(1, int(self.grid.get("worker_concurrency"))))
        scheduled = 0
        for p_idx, parent in enumerate(parents):
            partner = parents[(p_idx + 1) % len(parents)] if len(parents) > 1 else None
            for m_idx in range(muts_per_seed):
                op_id = ops[(round_index + p_idx + m_idx) % len(ops)]
                idem = f"r{round_index}:{parent.node_id}:{op_id}:{partner.node_id if partner else 'none'}"
                payload = {
                    "round": round_index,
                    "parent_id": parent.node_id,
                    "partner_id": partner.node_id if (partner and op_id == "cross_pollinate") else None,
                    "operator_id": op_id,
                }
                self.enqueue_task("mutate_and_verify", "idea_mutator", payload, idem)
                scheduled += 1
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO swarm_rounds (round_index, tasks_scheduled, scheduled_utc) VALUES (?, ?, ?)",
                (int(round_index), scheduled, self._now_utc()),
            )
        return scheduled

    def execute_leased_task(self, worker_id: str, task: Dict[str, Any]) -> Dict[str, Any]:
        payload = task["payload"]
        parent = self.archive.all_nodes.get(payload["parent_id"])
        if parent is None:
            self.fail_task(task["task_id"], f"missing_parent:{payload['parent_id']}")
            return {"ok": False, "reason": "missing_parent"}
        partner = self.archive.all_nodes.get(payload["partner_id"]) if payload.get("partner_id") else None
        child = self.mutator.mutate(parent, payload["operator_id"], partner=partner)
        eval_report = self.simulator.evaluate(child, list(self.archive.all_nodes.values()))
        promoted = self.persist_node(child)
        self.complete_task(task["task_id"], worker_id, child.receipt_hash)
        if promoted:
            self.post_message(
                worker_id,
                "intel_publisher",
                "elite_promoted",
                {
                    "node_id": child.node_id,
                    "depth_rung": child.depth_rung,
                    "composite_score": child.composite_score,
                    "operator_id": child.operator_id,
                    "receipt_hash": child.receipt_hash,
                },
            )
        return {"ok": True, "node_id": child.node_id, "promoted": promoted, "eval": eval_report}

    def run_persistent_rounds(self, rounds: Optional[int] = None) -> Dict[str, Any]:
        """Run multi-round persistent swarm execution with automatic stale-lease recovery between rounds."""
        total_rounds = int(rounds if rounds is not None else self.grid.get("mutation_rounds"))
        workers = [f"worker-{role}-{i}" for i, role in enumerate(self.grid.worker_roles())]
        completed = 0
        promoted_cnt = 0
        reclaimed_total = 0

        for r in range(total_rounds):
            rec = self.recover_stale_leases()
            reclaimed_total += rec["reclaimed"]
            self.schedule_mutation_round(r)
            cursor = 0
            while True:
                wid = workers[cursor % len(workers)]
                cursor += 1
                task = self.lease_next_task(wid, "idea_mutator")
                if task is None:
                    break
                res = self.execute_leased_task(wid, task)
                if res.get("ok"):
                    completed += 1
                    if res.get("promoted"):
                        promoted_cnt += 1

        return {
            "rounds_executed": total_rounds,
            "tasks_completed": completed,
            "elites_promoted": promoted_cnt,
            "stale_leases_reclaimed": reclaimed_total,
            "archive": self.archive.coverage_summary(),
            "queue_status": self.queue_status(),
            "grid_fingerprint": self.grid.cell_fingerprint(),
        }

    def queue_status(self) -> Dict[str, Any]:
        with self._connect() as conn:
            counts = {
                row["status"]: int(row["cnt"])
                for row in conn.execute("SELECT status, COUNT(*) AS cnt FROM swarm_tasks GROUP BY status").fetchall()
            }
            msg_cnt = int(conn.execute("SELECT COUNT(*) FROM swarm_messages").fetchone()[0])
            worker_cnt = int(conn.execute("SELECT COUNT(*) FROM swarm_workers").fetchone()[0])
        return {"tasks_by_status": counts, "messages": msg_cnt, "workers": worker_cnt}
