"""Day 2 & Day 6：基于 SQLite 的分布式语义任务队列（CAS + Lease + Heartbeat + Fencing Token）。

演示手册 3.4 中的关键并发控制机制：
1. Optimistic Lock / CAS：`UPDATE tasks SET status='RUNNING', version=version+1 ... WHERE status='QUEUED' AND version=?`
2. Lease：Worker 领取后持有租约，过期未续约的任务可被其他 Worker 重新领取；
3. Heartbeat：运行中续约；
4. Fencing Token：每次成功领取单调递增，旧 Worker 失去租约后尝试回写会被拒绝！

运行方式：
    python3 -m phase1_runtime.task_queue
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .state_machine import Status


@dataclass(frozen=True)
class TaskRow:
    task_id: str
    payload: dict[str, Any]
    status: Status
    version: int
    attempts: int
    max_attempts: int
    lease_owner: Optional[str]
    lease_until: Optional[float]
    fencing_token: int
    next_run_at: float
    last_error: Optional[str]
    result: Optional[dict[str, Any]]


class StaleFencingTokenError(RuntimeError):
    """旧 Worker 持有的 fencing_token 已过期，禁止覆写任务状态。"""


class SQLiteTaskQueue:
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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    lease_owner TEXT,
                    lease_until REAL,
                    fencing_token INTEGER NOT NULL DEFAULT 0,
                    next_run_at REAL NOT NULL DEFAULT 0,
                    last_error TEXT,
                    result_json TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_claim ON tasks (status, next_run_at)"
            )
        finally:
            conn.close()

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> TaskRow:
        return TaskRow(
            task_id=row["task_id"],
            payload=json.loads(row["payload_json"]),
            status=Status(row["status"]),
            version=row["version"],
            attempts=row["attempts"],
            max_attempts=row["max_attempts"],
            lease_owner=row["lease_owner"],
            lease_until=row["lease_until"],
            fencing_token=row["fencing_token"],
            next_run_at=row["next_run_at"],
            last_error=row["last_error"],
            result=json.loads(row["result_json"]) if row["result_json"] else None,
        )

    def enqueue(
        self,
        task_id: str,
        payload: dict[str, Any],
        *,
        max_attempts: int = 3,
        now: Optional[float] = None,
    ) -> bool:
        """幂等创建任务：已存在相同 task_id 时返回 False，不重复创建。"""
        ts = time.time() if now is None else now
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                INSERT INTO tasks (
                    task_id, payload_json, status, version, attempts, max_attempts,
                    fencing_token, next_run_at, created_at, updated_at
                )
                VALUES (?, ?, ?, 0, 0, ?, 0, ?, ?, ?)
                ON CONFLICT(task_id) DO NOTHING
                """,
                (task_id, json.dumps(payload, ensure_ascii=False), Status.QUEUED.value, max_attempts, ts, ts, ts),
            )
            return cur.rowcount == 1
        finally:
            conn.close()

    def get(self, task_id: str) -> Optional[TaskRow]:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            return self._row_to_task(row) if row else None
        finally:
            conn.close()

    def reclaim_expired_leases(self, *, now: Optional[float] = None) -> int:
        """回收租约过期的 RUNNING 任务，使其重新回到 QUEUED 等待其他 Worker 领取。"""
        ts = time.time() if now is None else now
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                UPDATE tasks
                SET status = ?,
                    lease_owner = NULL,
                    lease_until = NULL,
                    version = version + 1,
                    next_run_at = ?,
                    last_error = 'lease expired',
                    updated_at = ?
                WHERE status = ?
                  AND lease_until IS NOT NULL
                  AND lease_until <= ?
                """,
                (Status.QUEUED.value, ts, ts, Status.RUNNING.value, ts),
            )
            return cur.rowcount
        finally:
            conn.close()

    def claim_next(
        self,
        worker_id: str,
        *,
        lease_seconds: float = 30.0,
        now: Optional[float] = None,
    ) -> Optional[TaskRow]:
        """使用 CAS 条件更新原子领取一个可运行任务（支持先回收过期租约）。"""
        ts = time.time() if now is None else now
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT * FROM tasks
                WHERE (status = ? AND next_run_at <= ?)
                   OR (status = ? AND lease_until IS NOT NULL AND lease_until <= ?)
                ORDER BY created_at ASC
                LIMIT 1
                """,
                (Status.QUEUED.value, ts, Status.RUNNING.value, ts),
            ).fetchone()
            if row is None:
                conn.execute("COMMIT")
                return None

            cur = conn.execute(
                """
                UPDATE tasks
                SET status = ?,
                    version = version + 1,
                    attempts = attempts + 1,
                    lease_owner = ?,
                    lease_until = ?,
                    fencing_token = fencing_token + 1,
                    updated_at = ?
                WHERE task_id = ?
                  AND version = ?
                """,
                (
                    Status.RUNNING.value,
                    worker_id,
                    ts + lease_seconds,
                    ts,
                    row["task_id"],
                    row["version"],
                ),
            )
            if cur.rowcount != 1:
                conn.execute("ROLLBACK")
                return None

            updated = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (row["task_id"],)).fetchone()
            conn.execute("COMMIT")
            return self._row_to_task(updated)
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def claim_by_id_cas(
        self,
        task_id: str,
        expected_version: int,
        worker_id: str,
        *,
        lease_seconds: float = 30.0,
        now: Optional[float] = None,
    ) -> Optional[TaskRow]:
        """显式按 expected_version 领取，便于测试两个 Worker 同时竞争同一任务的场景。"""
        ts = time.time() if now is None else now
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                """
                UPDATE tasks
                SET status = ?,
                    version = version + 1,
                    attempts = attempts + 1,
                    lease_owner = ?,
                    lease_until = ?,
                    fencing_token = fencing_token + 1,
                    updated_at = ?
                WHERE task_id = ?
                  AND status = ?
                  AND version = ?
                """,
                (
                    Status.RUNNING.value,
                    worker_id,
                    ts + lease_seconds,
                    ts,
                    task_id,
                    Status.QUEUED.value,
                    expected_version,
                ),
            )
            if cur.rowcount != 1:
                conn.execute("ROLLBACK")
                return None
            row = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            conn.execute("COMMIT")
            return self._row_to_task(row)
        finally:
            conn.close()

    def heartbeat(
        self,
        task_id: str,
        worker_id: str,
        fencing_token: int,
        *,
        lease_seconds: float = 30.0,
        now: Optional[float] = None,
    ) -> None:
        ts = time.time() if now is None else now
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                UPDATE tasks
                SET lease_until = ?,
                    updated_at = ?
                WHERE task_id = ?
                  AND status = ?
                  AND lease_owner = ?
                  AND fencing_token = ?
                """,
                (ts + lease_seconds, ts, task_id, Status.RUNNING.value, worker_id, fencing_token),
            )
            if cur.rowcount != 1:
                raise StaleFencingTokenError(
                    f"心跳被拒绝：task={task_id}, worker={worker_id}, token={fencing_token} 已失效"
                )
        finally:
            conn.close()

    def mark_waiting_input(
        self,
        task_id: str,
        worker_id: str,
        fencing_token: int,
        *,
        now: Optional[float] = None,
    ) -> None:
        ts = time.time() if now is None else now
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                UPDATE tasks
                SET status = ?,
                    lease_owner = NULL,
                    lease_until = NULL,
                    version = version + 1,
                    updated_at = ?
                WHERE task_id = ?
                  AND status = ?
                  AND lease_owner = ?
                  AND fencing_token = ?
                """,
                (Status.WAITING_INPUT.value, ts, task_id, Status.RUNNING.value, worker_id, fencing_token),
            )
            if cur.rowcount != 1:
                raise StaleFencingTokenError(
                    f"无法转入 WAITING_INPUT：task={task_id}, token={fencing_token} 已失效"
                )
        finally:
            conn.close()

    def resume_waiting(self, task_id: str, *, now: Optional[float] = None) -> bool:
        """将 WAITING_INPUT 任务重新放回 QUEUED，不让 Worker 线程空等审批。"""
        ts = time.time() if now is None else now
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                UPDATE tasks
                SET status = ?,
                    next_run_at = ?,
                    version = version + 1,
                    updated_at = ?
                WHERE task_id = ?
                  AND status = ?
                """,
                (Status.QUEUED.value, ts, ts, task_id, Status.WAITING_INPUT.value),
            )
            return cur.rowcount == 1
        finally:
            conn.close()

    def complete(
        self,
        task_id: str,
        worker_id: str,
        fencing_token: int,
        result: dict[str, Any],
        *,
        now: Optional[float] = None,
    ) -> None:
        ts = time.time() if now is None else now
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                UPDATE tasks
                SET status = ?,
                    result_json = ?,
                    lease_owner = NULL,
                    lease_until = NULL,
                    version = version + 1,
                    updated_at = ?
                WHERE task_id = ?
                  AND status = ?
                  AND lease_owner = ?
                  AND fencing_token = ?
                """,
                (
                    Status.SUCCEEDED.value,
                    json.dumps(result, ensure_ascii=False),
                    ts,
                    task_id,
                    Status.RUNNING.value,
                    worker_id,
                    fencing_token,
                ),
            )
            if cur.rowcount != 1:
                raise StaleFencingTokenError(
                    f"完成写入被拒绝：task={task_id}, worker={worker_id}, token={fencing_token} 已失效"
                )
        finally:
            conn.close()

    def fail_or_requeue(
        self,
        task_id: str,
        worker_id: str,
        fencing_token: int,
        error: str,
        *,
        retry_delay_s: float = 0.0,
        fatal: bool = False,
        now: Optional[float] = None,
    ) -> Status:
        ts = time.time() if now is None else now
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT attempts, max_attempts FROM tasks
                WHERE task_id = ? AND status = ? AND lease_owner = ? AND fencing_token = ?
                """,
                (task_id, Status.RUNNING.value, worker_id, fencing_token),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise StaleFencingTokenError(
                    f"失败状态写入被拒绝：task={task_id}, worker={worker_id}, token={fencing_token} 已失效"
                )

            if fatal or row["attempts"] >= row["max_attempts"]:
                new_status = Status.FAILED
                next_run_at = ts
            else:
                new_status = Status.QUEUED
                next_run_at = ts + retry_delay_s

            conn.execute(
                """
                UPDATE tasks
                SET status = ?,
                    lease_owner = NULL,
                    lease_until = NULL,
                    next_run_at = ?,
                    last_error = ?,
                    version = version + 1,
                    updated_at = ?
                WHERE task_id = ?
                """,
                (new_status.value, next_run_at, error, ts, task_id),
            )
            conn.execute("COMMIT")
            return new_status
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()


def _demo() -> None:
    db = Path("data/task_queue_demo.db")
    if db.exists():
        db.unlink()
    q = SQLiteTaskQueue(db)
    now = 1000.0
    q.enqueue("task-001", {"repo": "langchain-ai/langgraph"}, now=now)

    print("=== 1. 两个 Worker 同时竞争同一任务（CAS）===")
    barrier = threading.Barrier(2)
    winners: list[str] = []

    def compete(worker_id: str) -> None:
        barrier.wait()
        task = q.claim_by_id_cas("task-001", expected_version=0, worker_id=worker_id, lease_seconds=5.0, now=now)
        if task is not None:
            winners.append(f"{worker_id}(token={task.fencing_token})")

    t1 = threading.Thread(target=compete, args=("worker-A",))
    t2 = threading.Thread(target=compete, args=("worker-B",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    print(f"  获胜者（必须只有一个）: {winners}")

    print("\n=== 2. 租约过期后被新 Worker 接管，旧 Worker 写入被 Fencing Token 拦截 ===")
    old_task = q.get("task-001")
    assert old_task is not None
    new_task = q.claim_next("worker-C", lease_seconds=10.0, now=now + 6.0)
    assert new_task is not None
    print(f"  新领取者: {new_task.lease_owner}, fencing_token={new_task.fencing_token}")

    try:
        q.complete("task-001", old_task.lease_owner or "", old_task.fencing_token, {"from": "stale"}, now=now + 7.0)
    except StaleFencingTokenError as exc:
        print(f"  [旧 Worker 被拦截] {exc}")

    q.complete("task-001", "worker-C", new_task.fencing_token, {"from": "worker-C"}, now=now + 8.0)
    print(f"  最终状态: {q.get('task-001')}")


if __name__ == "__main__":
    _demo()
