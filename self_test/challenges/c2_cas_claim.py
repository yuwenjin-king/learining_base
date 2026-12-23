"""挑战 2：修复并发领取任务的非原子 SQL，并用 Fencing Token 保护完成写入。

要求：
1. `claim_task_cas(conn, task_id, worker_id, expected_version)`:
   使用单条原子 `UPDATE ... WHERE task_id=? AND status='QUEUED' AND version=?` 领取任务，
   同时把 `version = version + 1`、`fencing_token = fencing_token + 1`、`lease_owner = worker_id`、`status = 'RUNNING'`。
   成功返回新的 `fencing_token`（int），竞争失败返回 `None`。
2. `complete_task_fenced(conn, task_id, worker_id, fencing_token)`:
   仅当 `status='RUNNING' AND lease_owner=? AND fencing_token=?` 时更新为 `'SUCCEEDED'`。
   成功返回 `True`，旧 Worker 或错误令牌返回 `False`。

验证命令：
    python3 -m self_test.quiz_cli challenges
"""

from __future__ import annotations

import sqlite3
from typing import Optional


def claim_task_cas(
    conn: sqlite3.Connection,
    task_id: str,
    worker_id: str,
    expected_version: int,
) -> Optional[int]:
    # TODO: 使用原子 CAS 条件更新替换下面的空实现
    raise NotImplementedError("请实现 claim_task_cas")


def complete_task_fenced(
    conn: sqlite3.Connection,
    task_id: str,
    worker_id: str,
    fencing_token: int,
) -> bool:
    # TODO: 校验 lease_owner 与 fencing_token 后更新为 SUCCEEDED
    raise NotImplementedError("请实现 complete_task_fenced")
