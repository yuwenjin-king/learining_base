"""Day 2 & Day 6：基于 SQLite 的分布式语义任务队列（CAS + Lease + Heartbeat + Fencing Token）。

【为什么需要写这么多机制，不能只用一个 `UPDATE tasks SET status='RUNNING'`？】
在多 Worker（或多进程）同时抢任务时，至少会遇到 3 类经典分布式故障：
1. **双领（Duplicate Claim）**：两个 Worker 同时读到任务是 QUEUED，然后都把它改成 RUNNING 并开始执行。
   -> 解决方案：原子 **CAS 条件更新**（`WHERE status='QUEUED' AND version=?`）。
2. **Worker 崩溃导致任务永远卡死**：Worker 把任务改成 RUNNING 后直接 `kill -9`，没人再管这个任务了。
   -> 解决方案：**Lease（租约）+ Heartbeat（心跳）**。Worker 领取时只获得一段有限时间的租约（如 30s），
      运行期间定期续约；过期未续约说明它可能已死，其他 Worker 可以接管。
3. **僵尸 Worker（Split-Brain / GC Pause）覆写新结果**：Worker A 只是卡顿了 10 秒（没真死），
   租约过期后 Worker B 接管并推进了任务；这时 A 苏醒了，以为自己还持有任务，把旧结果覆写进库！
   -> 解决方案：**Fencing Token（单调递增令牌）**。每次领取令牌 +1；所有回写（心跳/挂起/完成/失败）
      都必须带上 `AND fencing_token=?`，旧 Worker 的令牌已被淘汰，数据库会拒绝它的写入！

【为什么在 SQLite 里要特别设置 WAL、busy_timeout 与 BEGIN IMMEDIATE？】
- `PRAGMA journal_mode=WAL`：允许读写并发，减少多进程访问同一个 `.db` 时的阻塞；
- `PRAGMA busy_timeout=5000`：遇到短暂写锁冲突时自动等待最多 5 秒重试，而不是立刻抛 `database is locked`；
- `isolation_level=None`：关闭 Python `sqlite3` 的隐式事务猜测，由我们显式控制 `BEGIN IMMEDIATE / COMMIT / ROLLBACK`；
- `BEGIN IMMEDIATE`：在事务一开始就申请写锁，防止两个连接先以读锁查出同一行、再同时升级写锁导致死锁或失败。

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
        # 每次操作创建短连接：避免在多线程/多进程 demo 中共享同一个 sqlite3.Connection 引发线程安全报错。
        # 在高吞吐生产环境（如 PostgreSQL）里应改为连接池。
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
                    version INTEGER NOT NULL DEFAULT 0,       -- 乐观锁版本号：每次状态变化 +1
                    attempts INTEGER NOT NULL DEFAULT 0,      -- 累计被领取执行次数
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    lease_owner TEXT,                         -- 当前持有租约的 Worker ID
                    lease_until REAL,                         -- 租约过期时间戳（Unix 秒）
                    fencing_token INTEGER NOT NULL DEFAULT 0, -- 单调递增栅栏令牌：每次领取 +1，永不回退
                    next_run_at REAL NOT NULL DEFAULT 0,      -- 最早允许被领取的时间（用于退避延迟调度）
                    last_error TEXT,
                    result_json TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            # 复合索引 (status, next_run_at)：加速 claim_next 查询“当前可领取的 QUEUED 任务”。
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
        """幂等创建任务：已存在相同 task_id 时返回 False，不重复创建。

        为什么用 `ON CONFLICT(task_id) DO NOTHING`，而不是先 `SELECT` 判断不存在再 `INSERT`？
        因为“先查后插”存在时间窗口：两个并发请求可能同时查到不存在，然后第二个触发主键冲突报错。
        依靠数据库 PRIMARY KEY 唯一约束 + ON CONFLICT 才是原子的。
        """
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
        """回收租约过期的 RUNNING 任务，使其重新回到 QUEUED 等待其他 Worker 领取。

        在真实系统里通常由后台巡检协程/定时器定期调用，也可以像 claim_next 那样在领取时顺带接管。
        """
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
        """使用 CAS 条件更新原子领取一个可运行任务（支持直接接管租约已过期的任务）。"""
        ts = time.time() if now is None else now
        conn = self._connect()
        try:
            # 显式 BEGIN IMMEDIATE：先抢写锁再 SELECT，确保“挑选候选行 + CAS 更新”在同一临界区。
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

            # 关键 SQL：即使未来迁移到并发度更高的数据库（如 PostgreSQL/MySQL），
            # 只要保留 `WHERE task_id = ? AND version = ?`，也只有唯一一个 Worker 能更新成功！
            # 同时 fencing_token = fencing_token + 1，使前任 Worker 手里的旧令牌立即作废。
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
                # 没抢到（可能被别的 Worker 先改了 version），回滚并安全返回 None。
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
        """显式按 expected_version 领取，专门用于测试两个 Worker 同时竞争同一任务的场景。"""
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
        """运行中续约：顺便作为“我是否仍拥有该任务执行权”的在线校验。"""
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
            # 如果影响行数不是 1，说明租约已被回收或已被新 Worker 接管，必须立刻停手！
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
        """转入 WAITING_INPUT 时故意清空 lease_owner/lease_until。

        为什么？因为人工审批可能持续几小时甚至几天！
        如果不释放租约，要么 Worker 得白白挂着线程不断发心跳，要么租约过期被其他 Worker 误以为崩溃而重跑。
        """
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
        """将 WAITING_INPUT 任务重新放回 QUEUED，交给任意空闲 Worker 继续推进。

        WHERE 条件带上 `status = 'WAITING_INPUT'`：防止重复点击“批准”按钮时把已经完成或正在跑的任务重置。
        """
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
            # 必须同时核验 status / lease_owner / fencing_token：
            # 就算旧 Worker 的结果算对了，只要它已经失去租约，就不允许它覆盖新任 Worker 的状态。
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
        """根据 fatal 与 attempts/max_attempts 原子决定“彻底失败”还是“退避后重新入队”。"""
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
                # 用 next_run_at 实现非阻塞延迟重试：Worker 不必 sleep 占着线程等退避结束。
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
    # 用 Barrier 让两个线程尽量在同一瞬间发起 SQL，真实模拟竞态条件。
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
    # 人为把时钟拨快 6 秒（> lease_seconds=5.0），模拟 Worker A 卡死导致租约过期。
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
