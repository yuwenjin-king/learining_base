"""Day 6：幂等性（Idempotency Key + UNIQUE 约束）与 Transactional Outbox 示例。

对应手册 3.4 与 8.1：
1. 外部业务写入成功，但 Worker 在向 Runtime 报告完成前崩溃；
2. Runtime 重新调度尝试时，相同的 `idempotency_key` 命中唯一约束，直接返回原记录，不重复创建！
3. Outbox 表将业务写入与待发送事件放进同一个数据库事务，避免双写不一致。

运行方式：
    python3 -m phase1_runtime.idempotency
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LearningRecord:
    record_id: int
    idempotency_key: str
    task_id: str
    plan: str
    created_at: float
    deduplicated: bool


class IdempotentLearningRepository:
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
                CREATE TABLE IF NOT EXISTS learning_records (
                    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    task_id TEXT NOT NULL,
                    plan TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS outbox_events (
                    outbox_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    published INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                """
            )
        finally:
            conn.close()

    def save_learning_plan(
        self,
        task_id: str,
        plan: str,
        *,
        idempotency_key: str | None = None,
    ) -> LearningRecord:
        """幂等保存学习计划，并在同一事务内写入 Outbox 事件。"""
        key = idempotency_key or f"{task_id}:save_learning_plan"
        ts = time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                """
                INSERT INTO learning_records (idempotency_key, task_id, plan, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(idempotency_key) DO NOTHING
                """,
                (key, task_id, plan, ts),
            )
            inserted = cur.rowcount == 1
            row = conn.execute(
                "SELECT * FROM learning_records WHERE idempotency_key = ?",
                (key,),
            ).fetchone()

            if inserted:
                # 与业务写入处于同一个数据库事务中（Transactional Outbox）
                conn.execute(
                    """
                    INSERT INTO outbox_events (event_type, payload_json, published, created_at)
                    VALUES (?, ?, 0, ?)
                    """,
                    (
                        "LEARNING_PLAN_SAVED",
                        json.dumps({"task_id": task_id, "record_id": row["record_id"], "key": key}, ensure_ascii=False),
                        ts,
                    ),
                )

            conn.execute("COMMIT")
            return LearningRecord(
                record_id=row["record_id"],
                idempotency_key=row["idempotency_key"],
                task_id=row["task_id"],
                plan=row["plan"],
                created_at=row["created_at"],
                deduplicated=not inserted,
            )
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def count_records(self) -> int:
        conn = self._connect()
        try:
            return int(conn.execute("SELECT COUNT(*) FROM learning_records").fetchone()[0])
        finally:
            conn.close()

    def list_unpublished_outbox(self) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT outbox_id, event_type, payload_json FROM outbox_events WHERE published = 0 ORDER BY outbox_id ASC"
            ).fetchall()
            return [
                {"outbox_id": r["outbox_id"], "event_type": r["event_type"], "payload": json.loads(r["payload_json"])}
                for r in rows
            ]
        finally:
            conn.close()

    def mark_outbox_published(self, outbox_id: int) -> None:
        conn = self._connect()
        try:
            conn.execute("UPDATE outbox_events SET published = 1 WHERE outbox_id = ?", (outbox_id,))
        finally:
            conn.close()


def _demo() -> None:
    db = Path("data/idempotency_demo.db")
    if db.exists():
        db.unlink()
    repo = IdempotentLearningRepository(db)

    print("=== 模拟外部写入成功但确认丢失后的重复重试 ===")
    r1 = repo.save_learning_plan("task-001", "14 天 LangGraph 学习计划")
    r2 = repo.save_learning_plan("task-001", "14 天 LangGraph 学习计划（重试请求）")
    print(f"  第 1 次写入: record_id={r1.record_id}, deduplicated={r1.deduplicated}, plan={r1.plan}")
    print(f"  第 2 次重试: record_id={r2.record_id}, deduplicated={r2.deduplicated}, plan={r2.plan}")
    print(f"  数据库总记录数（应为 1）: {repo.count_records()}")
    print(f"  待发布 Outbox 事件（应为 1）: {repo.list_unpublished_outbox()}")


if __name__ == "__main__":
    _demo()
