import subprocess
import sys
import threading

import pytest

from phase1_runtime.mini_engine import MiniWorkflowEngine
from phase1_runtime.retry import NonRetryableError, RetryExhaustedError, RetryPolicy, execute_with_retry
from phase1_runtime.state_machine import Status
from phase1_runtime.task_queue import SQLiteTaskQueue, StaleFencingTokenError


def test_concurrent_cas_claim_only_one_winner(tmp_path):
    q = SQLiteTaskQueue(tmp_path / "q.db")
    q.enqueue("task-race", {"repo": "a/b"}, now=100.0)

    barrier = threading.Barrier(2)
    winners = []

    def worker(wid: str) -> None:
        barrier.wait()
        row = q.claim_by_id_cas("task-race", expected_version=0, worker_id=wid, now=100.0)
        if row is not None:
            winners.append(wid)

    t1 = threading.Thread(target=worker, args=("w1",))
    t2 = threading.Thread(target=worker, args=("w2",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert len(winners) == 1


def test_fencing_token_blocks_stale_worker(tmp_path):
    q = SQLiteTaskQueue(tmp_path / "q.db")
    q.enqueue("task-lease", {"repo": "a/b"}, now=100.0)

    w1 = q.claim_next("w1", lease_seconds=5.0, now=100.0)
    assert w1 is not None and w1.fencing_token == 1

    # 租约过期，w2 接管，fencing_token 递增为 2
    w2 = q.claim_next("w2", lease_seconds=10.0, now=106.0)
    assert w2 is not None and w2.lease_owner == "w2" and w2.fencing_token == 2

    with pytest.raises(StaleFencingTokenError):
        q.complete("task-lease", "w1", w1.fencing_token, {"bad": True}, now=107.0)

    q.complete("task-lease", "w2", w2.fencing_token, {"ok": True}, now=108.0)
    assert q.get("task-lease").status == Status.SUCCEEDED


def test_retry_policy_backoff_and_non_retryable():
    sleeps = []
    calls = {"n": 0}

    def flaky(_attempt: int) -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("transient 503")
        return "ok"

    policy = RetryPolicy(max_attempts=4, base_delay_s=1.0, factor=2.0, max_delay_s=30.0, jitter_ratio=0.0)
    res = execute_with_retry(flaky, policy, sleep_fn=sleeps.append)
    assert res.value == "ok"
    assert res.attempts == 3
    assert sleeps == [1.0, 2.0]

    with pytest.raises(NonRetryableError):
        execute_with_retry(lambda _: (_ for _ in ()).throw(NonRetryableError("bad auth")), policy, sleep_fn=sleeps.append)

    with pytest.raises(RetryExhaustedError):
        execute_with_retry(lambda _: (_ for _ in ()).throw(RuntimeError("always fail")), policy, sleep_fn=lambda _: None)


def test_mini_engine_recovery_and_human_approval(tmp_path):
    db = tmp_path / "engine.db"
    counts = {"analyze_repo": 0, "extract_knowledge": 0, "generate_plan": 0}

    def make_engine():
        eng = MiniWorkflowEngine(db, lease_seconds=5.0)
        orig = dict(eng.nodes)

        def wrap(name):
            def fn(tid, state):
                counts[name] += 1
                return orig[name](tid, state)

            return fn

        for k in counts:
            eng.nodes[k] = wrap(k)
        return eng

    eng = make_engine()
    assert eng.submit_task("task-rec", "langchain-ai/langgraph") is True
    assert eng.submit_task("task-rec", "langchain-ai/langgraph") is False

    # 第 1 次运行：在 extract_knowledge 完成后模拟崩溃
    out1 = eng.run_once("w1", crash_after="extract_knowledge")
    assert out1 is not None and out1.status == Status.QUEUED
    assert out1.executed_nodes == ["analyze_repo", "extract_knowledge"]

    # 第 2 次运行：恢复后应跳过已完成节点，并在 request_approval 挂起释放 Worker
    out2 = eng.run_once("w2")
    assert out2 is not None and out2.status == Status.WAITING_INPUT
    assert out2.skipped_nodes == ["analyze_repo", "extract_knowledge"]
    assert out2.executed_nodes == ["generate_plan"]
    assert counts == {"analyze_repo": 1, "extract_knowledge": 1, "generate_plan": 1}

    # 人工批准后恢复完成并幂等保存
    assert eng.submit_approval("task-rec", approved=True) is True
    out3 = eng.run_once("w3")
    assert out3 is not None and out3.status == Status.SUCCEEDED
    assert eng.learning_repo.count_records() == 1
    assert counts == {"analyze_repo": 1, "extract_knowledge": 1, "generate_plan": 1}


def test_mini_engine_budget_stops_infinite_loop(tmp_path):
    eng = MiniWorkflowEngine(tmp_path / "budget.db", max_steps=2)
    eng.submit_task("task-budget", "org/repo")
    out = eng.run_once("w1")
    assert out is not None and out.status == Status.FAILED
    assert len(out.executed_nodes) == 2


def test_subprocess_hard_crash_recovery(tmp_path):
    db = tmp_path / "hard_crash.db"
    cmd_base = [sys.executable, "-m", "phase1_runtime.mini_engine"]

    subprocess.run(
        [*cmd_base, "start", "--db", str(db), "--task-id", "sub-1", "--repo", "org/repo"],
        check=True,
    )
    # 模拟进程被硬杀死（os._exit(1)）
    crashed = subprocess.run(
        [*cmd_base, "run", "--db", str(db), "--crash-after", "analyze_repo", "--hard-crash"],
        check=False,
    )
    assert crashed.returncode == 1

    # 将租约视为已过期后，新进程接管恢复（验证跨进程 Checkpoint）
    eng = MiniWorkflowEngine(db, lease_seconds=5.0)
    task = eng.queue.get("sub-1")
    assert task is not None
    out = eng.run_once("recovery-worker", now=(task.lease_until or 0) + 1.0)
    assert out is not None and out.status == Status.WAITING_INPUT
    assert out.skipped_nodes == ["analyze_repo"]
    assert out.executed_nodes == ["extract_knowledge", "generate_plan"]
