"""Day 4：SQLite Checkpoint 与 Event Store（可恢复状态快照 + 历史事件审计）。

对应手册第 5 章：
- Checkpoint 不仅保存状态，还保存 step、next_nodes 与 graph_version；
- 支持按 thread_id 获取最新快照、查看历史、回滚到任意历史快照；
- Pending Writes 记录当前 Superstep 已完成但整轮尚未提交的节点输出；
- Event Store 记录追加写（Append-only）执行事件流。

运行方式：
    python3 -m phase1_runtime.checkpoint
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass(frozen=True)
class Checkpoint:
    thread_id: str
    checkpoint_id: str
    step: int
    state: dict[str, Any]
    next_nodes: list[str]
    graph_version: str
    parent_checkpoint_id: Optional[str]
    created_at: float


@dataclass(frozen=True)
class RuntimeEvent:
    event_id: int
    thread_id: str
    event_type: str
    payload: dict[str, Any]
    created_at: float


class SQLiteCheckpointStore:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL UNIQUE,
                    parent_checkpoint_id TEXT,
                    step INTEGER NOT NULL,
                    state_json TEXT NOT NULL,
                    next_nodes_json TEXT NOT NULL,
                    graph_version TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_cp_thread_seq
                    ON checkpoints (thread_id, seq DESC);

                CREATE TABLE IF NOT EXISTS pending_writes (
                    thread_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    node_name TEXT NOT NULL,
                    output_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (thread_id, step, node_name)
                );

                CREATE TABLE IF NOT EXISTS events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_thread
                    ON events (thread_id, event_id ASC);
                """
            )
        finally:
            conn.close()

    @staticmethod
    def _row_to_cp(row: sqlite3.Row) -> Checkpoint:
        return Checkpoint(
            thread_id=row["thread_id"],
            checkpoint_id=row["checkpoint_id"],
            step=row["step"],
            state=json.loads(row["state_json"]),
            next_nodes=json.loads(row["next_nodes_json"]),
            graph_version=row["graph_version"],
            parent_checkpoint_id=row["parent_checkpoint_id"],
            created_at=row["created_at"],
        )

    def save_checkpoint(
        self,
        thread_id: str,
        step: int,
        state: dict[str, Any],
        next_nodes: list[str],
        *,
        graph_version: str = "v1",
        parent_checkpoint_id: Optional[str] = None,
    ) -> Checkpoint:
        checkpoint_id = f"cp-{step:03d}-{uuid.uuid4().hex[:8]}"
        ts = time.time()
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO checkpoints (
                    thread_id, checkpoint_id, parent_checkpoint_id,
                    step, state_json, next_nodes_json, graph_version, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    checkpoint_id,
                    parent_checkpoint_id,
                    step,
                    json.dumps(state, ensure_ascii=False),
                    json.dumps(next_nodes, ensure_ascii=False),
                    graph_version,
                    ts,
                ),
            )
            return Checkpoint(
                thread_id=thread_id,
                checkpoint_id=checkpoint_id,
                step=step,
                state=state,
                next_nodes=next_nodes,
                graph_version=graph_version,
                parent_checkpoint_id=parent_checkpoint_id,
                created_at=ts,
            )
        finally:
            conn.close()

    def load_latest(self, thread_id: str) -> Optional[Checkpoint]:
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT * FROM checkpoints
                WHERE thread_id = ?
                ORDER BY seq DESC
                LIMIT 1
                """,
                (thread_id,),
            ).fetchone()
            return self._row_to_cp(row) if row else None
        finally:
            conn.close()

    def load_by_id(self, checkpoint_id: str) -> Optional[Checkpoint]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM checkpoints WHERE checkpoint_id = ?",
                (checkpoint_id,),
            ).fetchone()
            return self._row_to_cp(row) if row else None
        finally:
            conn.close()

    def list_history(self, thread_id: str) -> list[Checkpoint]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM checkpoints
                WHERE thread_id = ?
                ORDER BY seq ASC
                """,
                (thread_id,),
            ).fetchall()
            return [self._row_to_cp(r) for r in rows]
        finally:
            conn.close()

    def save_pending_write(self, thread_id: str, step: int, node_name: str, output: dict[str, Any]) -> None:
        """保存同一 Superstep 内单个节点的中间写入（避免并行节点部分失败时重算已成功节点）。"""
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO pending_writes (thread_id, step, node_name, output_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(thread_id, step, node_name)
                DO UPDATE SET output_json = excluded.output_json, created_at = excluded.created_at
                """,
                (thread_id, step, node_name, json.dumps(output, ensure_ascii=False), time.time()),
            )
        finally:
            conn.close()

    def load_pending_writes(self, thread_id: str, step: int) -> dict[str, dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT node_name, output_json FROM pending_writes
                WHERE thread_id = ? AND step = ?
                """,
                (thread_id, step),
            ).fetchall()
            return {r["node_name"]: json.loads(r["output_json"]) for r in rows}
        finally:
            conn.close()

    def clear_pending_writes(self, thread_id: str, step: int) -> None:
        conn = self._connect()
        try:
            conn.execute(
                "DELETE FROM pending_writes WHERE thread_id = ? AND step = ?",
                (thread_id, step),
            )
        finally:
            conn.close()

    def append_event(self, thread_id: str, event_type: str, payload: dict[str, Any]) -> int:
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                INSERT INTO events (thread_id, event_type, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (thread_id, event_type, json.dumps(payload, ensure_ascii=False), time.time()),
            )
            return int(cur.lastrowid)
        finally:
            conn.close()

    def list_events(self, thread_id: str) -> list[RuntimeEvent]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM events WHERE thread_id = ? ORDER BY event_id ASC",
                (thread_id,),
            ).fetchall()
            return [
                RuntimeEvent(
                    event_id=r["event_id"],
                    thread_id=r["thread_id"],
                    event_type=r["event_type"],
                    payload=json.loads(r["payload_json"]),
                    created_at=r["created_at"],
                )
                for r in rows
            ]
        finally:
            conn.close()


def _demo() -> None:
    db = Path("data/checkpoint_demo.db")
    if db.exists():
        db.unlink()
    store = SQLiteCheckpointStore(db)
    tid = "github-learning-001"

    cp1 = store.save_checkpoint(
        tid, 1, {"repo": "langchain-ai/langgraph", "summary": "已分析目录结构"}, ["knowledge"]
    )
    store.append_event(tid, "NODE_COMPLETED", {"node": "analyze_repo", "cp": cp1.checkpoint_id})

    cp2 = store.save_checkpoint(
        tid, 2, {"repo": "langchain-ai/langgraph", "summary": "已分析目录结构", "knowledge": "Pregel/Checkpoint"}, ["plan"],
        parent_checkpoint_id=cp1.checkpoint_id,
    )
    store.append_event(tid, "NODE_COMPLETED", {"node": "extract_knowledge", "cp": cp2.checkpoint_id})

    print("=== 最新 Checkpoint ===")
    latest = store.load_latest(tid)
    print(f"  id={latest.checkpoint_id}, step={latest.step}, next={latest.next_nodes}, state={latest.state}")

    print("\n=== 历史 Checkpoint 列表 ===")
    for cp in store.list_history(tid):
        print(f"  step={cp.step} id={cp.checkpoint_id} parent={cp.parent_checkpoint_id} next={cp.next_nodes}")

    print("\n=== Pending Writes 演示 ===")
    store.save_pending_write(tid, 3, "analyze_code", {"code_score": 9})
    print("  已保存并行节点 pending writes:", store.load_pending_writes(tid, 3))


if __name__ == "__main__":
    _demo()
