"""Day 6：幂等性（Idempotency Key + UNIQUE 约束）与 Transactional Outbox 示例。

【为什么光靠 Checkpoint 或 Event History 还是不够？】（对应手册 8.1）
思考这个必考场景（双写非原子问题）：
1. Worker 向业务库写入“学习计划”；
2. 业务库写入成功；
3. **就在这一毫秒，Worker 崩了**，还没来得及向 Runtime 报告完成或更新 Checkpoint！
4. 新 Worker 恢复后，认为上一步没完成，于是再次调用“保存学习计划”。
由于绝大多数执行引擎都是 **at-least-once（至少一次）** 语义，没有幂等保护就会重复创建脏数据。

【本文件的两道核心防线】
1. **Idempotency Key + 数据库 UNIQUE 约束**：
   - 使用业务上稳定的键（例如 `{task_id}:save_learning_plan`，**绝不能**用随机 UUID！）；
   - 通过 `INSERT ... ON CONFLICT(idempotency_key) DO NOTHING` 让数据库保证原子去重；
   - 重复请求直接读回并返回**第一次成功写入的那条记录**，而不是报错或覆盖。
2. **Transactional Outbox（事务性发件箱）**：
   - 写完业务表后通常还要通知下游/发消息队列，如果分两步做，可能“库提交了但消息丢了”；
   - 把“业务记录”和“待发事件 `outbox_events`”放进**同一个数据库事务**，要么全成功要么全回滚；
   - 后台投递进程再异步轮询 `published = 0` 发送消息并标记为已发布（消费者侧同样需幂等）。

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
    # 明确告诉调用方本次返回是“新建记录”还是“命中幂等去重返回旧记录”，方便监控重试比例。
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
                -- idempotency_key 必须加 UNIQUE 约束：这是防并发双写最终、最可靠的物理防线。
                -- 应用层“先 SELECT 看存不存在，再 INSERT”在高并发下一定会失效！
                CREATE TABLE IF NOT EXISTS learning_records (
                    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    task_id TEXT NOT NULL,
                    plan TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                -- Outbox 表：与业务表处于同一个数据库中，才能借助本地 ACID 事务保证一致性。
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
        # 默认幂等键只依赖稳定的 task_id 和操作名，确保无论重试多少次、换哪台 Worker，算出来的键都完全一致！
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
            # 通过 rowcount 精准判断“本次是否真的插入了新行”：
            # 1 -> 首次执行；0 -> 命中 UNIQUE 冲突（重复重试）。
            inserted = cur.rowcount == 1
            row = conn.execute(
                "SELECT * FROM learning_records WHERE idempotency_key = ?",
                (key,),
            ).fetchone()

            if inserted:
                # 关键细节：只有首次真正插入时才写 Outbox 事件！
                # 重复重试既不重复创建业务记录，也不会向外多发一条重复事件。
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
        """后台投递器确认消息队列接收成功后，回标 published=1。"""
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
    # 故意传入不同内容模拟重试，验证幂等返回的是第一次已落盘的权威记录。
    r2 = repo.save_learning_plan("task-001", "14 天 LangGraph 学习计划（重试请求）")
    print(f"  第 1 次写入: record_id={r1.record_id}, deduplicated={r1.deduplicated}, plan={r1.plan}")
    print(f"  第 2 次重试: record_id={r2.record_id}, deduplicated={r2.deduplicated}, plan={r2.plan}")
    print(f"  数据库总记录数（应为 1）: {repo.count_records()}")
    print(f"  待发布 Outbox 事件（应为 1）: {repo.list_unpublished_outbox()}")


if __name__ == "__main__":
    _demo()
