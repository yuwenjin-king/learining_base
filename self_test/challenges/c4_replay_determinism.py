"""挑战 4：实现确定性 Replay 核心判定函数（模拟 Temporal Workflow 重放）。

要求：
`replay_activity_step(history, cursor, activity_name, executor)`:
- `history`: list[tuple[str, Any]]，每项为 `(recorded_activity_name, recorded_result)`
- `cursor`: 当前重放游标（从 0 开始）
- 如果 `cursor < len(history)`：
  - 若 `history[cursor][0] == activity_name`：返回 `(history[cursor][1], cursor + 1, True)`（replayed=True，严禁调用 executor！）
  - 若不一致：抛出 `NonDeterminismError`
- 如果 `cursor >= len(history)`：
  - 调用 `result = executor()`
  - 将 `(activity_name, result)` 追加到 `history`
  - 返回 `(result, cursor + 1, False)`（replayed=False）

验证命令：
    python3 -m self_test.quiz_cli challenges
"""

from __future__ import annotations

from typing import Any, Callable


class NonDeterminismError(RuntimeError):
    """Replay 请求的 Activity 与历史记录不一致。"""


def replay_activity_step(
    history: list[tuple[str, Any]],
    cursor: int,
    activity_name: str,
    executor: Callable[[], Any],
) -> tuple[Any, int, bool]:
    # TODO: 实现确定性 Replay 分支判断
    raise NotImplementedError("请实现 replay_activity_step")
