"""挑战 3：实现指数退避计算 + 数据库唯一约束幂等保存。

要求：
1. `compute_backoff_delay(retry_index, base=1.0, factor=2.0, cap=30.0)`:
   - retry_index 从 1 开始（< 1 时抛出 ValueError）
   - 公式：`min(cap, base * factor ** (retry_index - 1))`
2. `idempotent_save(conn, idempotency_key, plan)`:
   - 表结构为 `records(id INTEGER PRIMARY KEY AUTOINCREMENT, idempotency_key TEXT UNIQUE NOT NULL, plan TEXT NOT NULL)`
   - 使用 `INSERT ... ON CONFLICT(idempotency_key) DO NOTHING` 写入；
   - 无论首次写入还是重复重试，都查询并返回 `(record_id, saved_plan, deduplicated)`：
     首次插入 `deduplicated=False`，命中冲突返回原记录且 `deduplicated=True`。

验证命令：
    python3 -m self_test.quiz_cli challenges
"""

from __future__ import annotations

import sqlite3


def compute_backoff_delay(
    retry_index: int,
    *,
    base: float = 1.0,
    factor: float = 2.0,
    cap: float = 30.0,
) -> float:
    # TODO: 实现指数退避公式
    raise NotImplementedError("请实现 compute_backoff_delay")


def idempotent_save(
    conn: sqlite3.Connection,
    idempotency_key: str,
    plan: str,
) -> tuple[int, str, bool]:
    # TODO: 实现基于 UNIQUE 约束的幂等写入
    raise NotImplementedError("请实现 idempotent_save")
