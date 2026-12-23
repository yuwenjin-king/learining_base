"""挑战 1：实现带 Guard 的任务状态机转换函数。

要求：
1. 仅允许以下合法边：
   - CREATED -> QUEUED, CANCELLED
   - QUEUED -> RUNNING, CANCELLED
   - RUNNING -> RETRY_WAIT (仅当 attempts < max_attempts)
   - RUNNING -> FAILED (始终允许；若为 retry_exhausted，需要 attempts >= max_attempts)
   - RUNNING -> WAITING_INPUT, SUCCEEDED, CANCELLED
   - WAITING_INPUT -> RUNNING, CANCELLED
   - RETRY_WAIT -> QUEUED, FAILED, CANCELLED
2. 终态（SUCCEEDED / FAILED / CANCELLED）禁止再转换到任何状态；
3. 不合法或 Guard 不满足时，抛出 ValueError。

验证命令：
    python3 -m self_test.quiz_cli challenges
"""

from __future__ import annotations

from phase1_runtime.state_machine import Status


def transition_with_guard(
    current: Status,
    target: Status,
    *,
    attempts: int = 0,
    max_attempts: int = 3,
) -> Status:
    # TODO: 在此实现你的状态机转换逻辑
    raise NotImplementedError("请实现 transition_with_guard")
