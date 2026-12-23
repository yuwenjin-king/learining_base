"""动手编程挑战自动评测器（可评测用户练习文件，也可自检参考答案）。"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from typing import Callable

from phase1_runtime.state_machine import Status
from self_test import solutions
from self_test.challenges import c1_fsm_guard, c2_cas_claim, c3_backoff_idempotency, c4_replay_determinism


@dataclass(frozen=True)
class ChallengeResult:
    cid: str
    title: str
    status: str  # PASS | TODO | FAIL
    message: str
    file_path: str
    hint: str


def _check_c1(fn) -> None:
    assert fn(Status.CREATED, Status.QUEUED) == Status.QUEUED
    assert fn(Status.RUNNING, Status.RETRY_WAIT, attempts=1, max_attempts=3) == Status.RETRY_WAIT
    assert fn(Status.WAITING_INPUT, Status.RUNNING) == Status.RUNNING
    assert fn(Status.RUNNING, Status.SUCCEEDED) == Status.SUCCEEDED

    for bad_args in (
        (Status.CREATED, Status.SUCCEEDED, 0, 3),
        (Status.SUCCEEDED, Status.RUNNING, 0, 3),
        (Status.FAILED, Status.QUEUED, 0, 3),
        (Status.RUNNING, Status.RETRY_WAIT, 3, 3),
    ):
        try:
            fn(bad_args[0], bad_args[1], attempts=bad_args[2], max_attempts=bad_args[3])
        except ValueError:
            pass
        else:
            raise AssertionError(f"预期抛出 ValueError: {bad_args}")


def _check_c2(claim_fn, complete_fn) -> None:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE tasks (
            task_id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            version INTEGER NOT NULL,
            fencing_token INTEGER NOT NULL,
            lease_owner TEXT
        )
        """
    )
    conn.execute("INSERT INTO tasks VALUES ('t1', 'QUEUED', 0, 0, NULL)")
    conn.commit()

    # 竞争领取：两个线程同时传 expected_version=0，只能有一个成功
    lock = threading.Lock()
    barrier = threading.Barrier(2)
    results = []
    errors: list[BaseException] = []

    def racer(wid: str) -> None:
        barrier.wait()
        try:
            with lock:
                token = claim_fn(conn, "t1", wid, 0)
                results.append((wid, token))
        except BaseException as exc:  # noqa: BLE001
            with lock:
                errors.append(exc)

    t1 = threading.Thread(target=racer, args=("w1",))
    t2 = threading.Thread(target=racer, args=("w2",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    if errors:
        raise errors[0]

    winners = [(w, t) for w, t in results if t is not None]
    assert len(winners) == 1, f"必须恰好 1 个 Worker 领取成功，实际: {results}"
    win_worker, win_token = winners[0]
    assert win_token == 1, f"首次领取 fencing_token 应为 1，实际: {win_token}"

    # 错误 fencing_token 无法完成写入
    assert complete_fn(conn, "t1", win_worker, win_token - 1) is False
    assert complete_fn(conn, "t1", "other-worker", win_token) is False
    assert complete_fn(conn, "t1", win_worker, win_token) is True
    assert complete_fn(conn, "t1", win_worker, win_token) is False

    status_row = conn.execute("SELECT status FROM tasks WHERE task_id='t1'").fetchone()
    assert status_row[0] == "SUCCEEDED"


def _check_c3(backoff_fn, save_fn) -> None:
    delays = [backoff_fn(i, base=1.0, factor=2.0, cap=30.0) for i in range(1, 7)]
    assert delays == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0], f"退避序列错误: {delays}"
    assert sum(delays) == 61.0
    try:
        backoff_fn(0)
    except ValueError:
        pass
    else:
        raise AssertionError("retry_index=0 应抛出 ValueError")

    conn = sqlite3.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            idempotency_key TEXT UNIQUE NOT NULL,
            plan TEXT NOT NULL
        )
        """
    )
    r1 = save_fn(conn, "task-1:save", "Plan v1")
    r2 = save_fn(conn, "task-1:save", "Plan v2 on retry")
    assert r1[2] is False, "首次插入 deduplicated 应为 False"
    assert r2[2] is True, "重复写入 deduplicated 应为 True"
    assert r1[0] == r2[0] and r2[1] == "Plan v1", f"重复写入应返回原记录: r1={r1}, r2={r2}"
    count = conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
    assert count == 1, f"数据库行数应为 1，实际: {count}"


def _check_c4(replay_fn) -> None:
    calls = {"analyze": 0, "plan": 0}

    def run_analyze():
        calls["analyze"] += 1
        return "summary-A"

    def run_plan():
        calls["plan"] += 1
        return "plan-B"

    history: list[tuple[str, object]] = []
    val1, cur, replayed = replay_fn(history, 0, "analyze", run_analyze)
    assert (val1, cur, replayed) == ("summary-A", 1, False)
    assert calls["analyze"] == 1

    # Replay：从 cursor=0 重放，命中历史后绝不应再次调用 executor
    val1_r, cur_r, replayed_r = replay_fn(history, 0, "analyze", run_analyze)
    assert (val1_r, cur_r, replayed_r) == ("summary-A", 1, True)
    assert calls["analyze"] == 1, "Replay 命中历史时不应重新执行 Activity！"

    # 继续推进到新步骤
    val2, cur_r, replayed2 = replay_fn(history, cur_r, "plan", run_plan)
    assert (val2, cur_r, replayed2) == ("plan-B", 2, False)
    assert calls["plan"] == 1

    # 非确定性冲突检测
    try:
        replay_fn(history, 0, "different_activity", run_plan)
    except c4_replay_determinism.NonDeterminismError:
        pass
    else:
        raise AssertionError("历史与当前请求不一致时应抛出 NonDeterminismError")


def _run_one(cid: str, title: str, file_path: str, hint: str, test_fn: Callable[[], None]) -> ChallengeResult:
    try:
        test_fn()
        return ChallengeResult(cid, title, "PASS", "所有断言通过", file_path, hint)
    except NotImplementedError as exc:
        return ChallengeResult(cid, title, "TODO", str(exc) or "尚未实现", file_path, hint)
    except Exception as exc:  # noqa: BLE001
        return ChallengeResult(cid, title, "FAIL", f"{type(exc).__name__}: {exc}", file_path, hint)


def grade_challenges(*, use_solutions: bool = False) -> list[ChallengeResult]:
    if use_solutions:
        c1_fn = solutions.transition_with_guard
        c2_claim, c2_complete = solutions.claim_task_cas, solutions.complete_task_fenced
        c3_backoff, c3_save = solutions.compute_backoff_delay, solutions.idempotent_save
        c4_fn = solutions.replay_activity_step
    else:
        c1_fn = c1_fsm_guard.transition_with_guard
        c2_claim, c2_complete = c2_cas_claim.claim_task_cas, c2_cas_claim.complete_task_fenced
        c3_backoff, c3_save = c3_backoff_idempotency.compute_backoff_delay, c3_backoff_idempotency.idempotent_save
        c4_fn = c4_replay_determinism.replay_activity_step

    return [
        _run_one(
            "c1",
            "状态机合法转换与 Retry Guard",
            "self_test/challenges/c1_fsm_guard.py",
            "参考 phase1_runtime/state_machine.py 中的 TRANSITION_TABLE 与 Guard",
            lambda: _check_c1(c1_fn),
        ),
        _run_one(
            "c2",
            "SQLite CAS 并发领取与 Fencing Token 保护",
            "self_test/challenges/c2_cas_claim.py",
            "UPDATE 条件中必须同时校验 status/version 或 lease_owner/fencing_token，并检查 rowcount == 1",
            lambda: _check_c2(c2_claim, c2_complete),
        ),
        _run_one(
            "c3",
            "指数退避公式与 UNIQUE 幂等写入",
            "self_test/challenges/c3_backoff_idempotency.py",
            "用 INSERT ... ON CONFLICT(idempotency_key) DO NOTHING，再按 rowcount 判断是否 deduplicated",
            lambda: _check_c3(c3_backoff, c3_save),
        ),
        _run_one(
            "c4",
            "Temporal 确定性 Replay 判定",
            "self_test/challenges/c4_replay_determinism.py",
            "cursor < len(history) 时必须对比 activity_name，匹配直接复用结果，不匹配抛出 NonDeterminismError",
            lambda: _check_c4(c4_fn),
        ),
    ]
