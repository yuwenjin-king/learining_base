"""4 道编程挑战的参考答案（可用 `python3 -m self_test.quiz_cli challenges --show-solution <id>` 查看）。"""

from __future__ import annotations

import sqlite3
from typing import Any, Callable, Optional

from phase1_runtime.state_machine import Status
from self_test.challenges.c4_replay_determinism import NonDeterminismError


_LEGAL_EDGES: dict[Status, set[Status]] = {
    Status.CREATED: {Status.QUEUED, Status.CANCELLED},
    Status.QUEUED: {Status.RUNNING, Status.CANCELLED},
    Status.RUNNING: {
        Status.WAITING_INPUT,
        Status.RETRY_WAIT,
        Status.SUCCEEDED,
        Status.FAILED,
        Status.CANCELLED,
    },
    Status.WAITING_INPUT: {Status.RUNNING, Status.CANCELLED},
    Status.RETRY_WAIT: {Status.QUEUED, Status.FAILED, Status.CANCELLED},
}


def transition_with_guard(
    current: Status,
    target: Status,
    *,
    attempts: int = 0,
    max_attempts: int = 3,
) -> Status:
    if target not in _LEGAL_EDGES.get(current, set()):
        raise ValueError(f"Invalid transition: {current.value} -> {target.value}")
    if current == Status.RUNNING and target == Status.RETRY_WAIT and attempts >= max_attempts:
        raise ValueError(f"Retry budget exhausted: attempts={attempts} >= max_attempts={max_attempts}")
    return target


def claim_task_cas(
    conn: sqlite3.Connection,
    task_id: str,
    worker_id: str,
    expected_version: int,
) -> Optional[int]:
    cur = conn.execute(
        """
        UPDATE tasks
        SET status = 'RUNNING',
            version = version + 1,
            fencing_token = fencing_token + 1,
            lease_owner = ?
        WHERE task_id = ?
          AND status = 'QUEUED'
          AND version = ?
        """,
        (worker_id, task_id, expected_version),
    )
    if cur.rowcount != 1:
        return None
    row = conn.execute("SELECT fencing_token FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
    return int(row[0]) if row else None


def complete_task_fenced(
    conn: sqlite3.Connection,
    task_id: str,
    worker_id: str,
    fencing_token: int,
) -> bool:
    cur = conn.execute(
        """
        UPDATE tasks
        SET status = 'SUCCEEDED',
            version = version + 1,
            lease_owner = NULL
        WHERE task_id = ?
          AND status = 'RUNNING'
          AND lease_owner = ?
          AND fencing_token = ?
        """,
        (task_id, worker_id, fencing_token),
    )
    return cur.rowcount == 1


def compute_backoff_delay(
    retry_index: int,
    *,
    base: float = 1.0,
    factor: float = 2.0,
    cap: float = 30.0,
) -> float:
    if retry_index < 1:
        raise ValueError("retry_index 必须 >= 1")
    return min(cap, base * (factor ** (retry_index - 1)))


def idempotent_save(
    conn: sqlite3.Connection,
    idempotency_key: str,
    plan: str,
) -> tuple[int, str, bool]:
    cur = conn.execute(
        """
        INSERT INTO records (idempotency_key, plan)
        VALUES (?, ?)
        ON CONFLICT(idempotency_key) DO NOTHING
        """,
        (idempotency_key, plan),
    )
    inserted = cur.rowcount == 1
    row = conn.execute(
        "SELECT id, plan FROM records WHERE idempotency_key = ?",
        (idempotency_key,),
    ).fetchone()
    return int(row[0]), str(row[1]), not inserted


def replay_activity_step(
    history: list[tuple[str, Any]],
    cursor: int,
    activity_name: str,
    executor: Callable[[], Any],
) -> tuple[Any, int, bool]:
    if cursor < len(history):
        recorded_name, recorded_result = history[cursor]
        if recorded_name != activity_name:
            raise NonDeterminismError(
                f"Non-determinism at cursor={cursor}: expected {recorded_name!r}, got {activity_name!r}"
            )
        return recorded_result, cursor + 1, True
    result = executor()
    history.append((activity_name, result))
    return result, cursor + 1, False
