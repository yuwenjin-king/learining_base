"""Day 5 & Day 7：Mini Workflow Engine（把前面 5 个原语串联成真正可恢复的执行引擎）。

【为什么要从零写这个引擎？】
前面 5 个文件各自解决一个单点问题：
- `state_machine.py`：定义合法状态流转；
- `task_queue.py`：CAS 领取、Lease、Heartbeat、Fencing Token；
- `retry.py`：退避重试与超时；
- `checkpoint.py`：每步同步快照 + 事件日志；
- `idempotency.py`：防重试产生重复业务数据。

把它们拼起来后，你就能看清 **LangGraph 和 Temporal 底层到底在干什么**：
    submit_task -> [SQLite Queue] -> Worker CAS 领取 -> 读最新 Checkpoint
    -> 逐节点执行（Heartbeat + Retry + 同步写 Checkpoint）
    -> 遇到 ApprovalRequired 则“释放 Worker”等人工输入
    -> 审批后重新入队，跳过已完成节点，幂等写入业务表 -> SUCCEEDED

【核心链路】（对应手册统一案例：GitHub 项目知识学习 Agent）
    analyze_repo -> extract_knowledge -> generate_plan -> request_approval -> save_plan

CLI 跨进程崩溃恢复实验：
    python3 -m phase1_runtime.mini_engine start --db data/mini.db --task-id demo-1 --repo langchain-ai/langgraph
    python3 -m phase1_runtime.mini_engine run   --db data/mini.db --crash-after extract_knowledge --hard-crash
    sleep 6  # 等待 5s 租约过期，模拟新 Worker 接管
    python3 -m phase1_runtime.mini_engine run   --db data/mini.db
    python3 -m phase1_runtime.mini_engine approve --db data/mini.db --task-id demo-1 --decision true
    python3 -m phase1_runtime.mini_engine run   --db data/mini.db
    python3 -m phase1_runtime.mini_engine status --db data/mini.db --task-id demo-1
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Optional

from .checkpoint import SQLiteCheckpointStore
from .idempotency import IdempotentLearningRepository
from .retry import NonRetryableError, RetryPolicy, execute_with_retry
from .state_machine import Status
from .task_queue import SQLiteTaskQueue, TaskRow

StepFn = Callable[[str, dict[str, Any]], dict[str, Any]]


@dataclass
class StepOutcome:
    task_id: str
    status: Status
    executed_nodes: list[str]
    skipped_nodes: list[str]
    result: Optional[dict[str, Any]] = None


# 为什么用“异常”表达人工审批挂起，而不是返回某个特殊 dict？
# 类比 LangGraph 的 `interrupt()` 设计：挂起信号可以穿透任意嵌套层直接把控制权交回引擎主循环；
# 而且通过把它加入 `non_retryable_types`，重试器会立刻透传，不会把“正常等审批”当成故障重试！
class ApprovalRequired(Exception):
    """节点触发人工审批挂起信号，让 Worker 释放任务并转入 WAITING_INPUT。"""

    def __init__(self, prompt: dict[str, Any]):
        self.prompt = prompt
        super().__init__(str(prompt))


# 继承 NonRetryableError：超预算属于确定性终止条件，绝不能再自动重试入队！
class BudgetExceededError(NonRetryableError):
    """超过最大执行步数预算，终止任务防止无限循环。"""


class MiniWorkflowEngine:
    """简化版持久化工作流执行引擎（用于理解 LangGraph / Temporal 底层机制）。"""

    NODE_ORDER = [
        "analyze_repo",
        "extract_knowledge",
        "generate_plan",
        "request_approval",
        "save_plan",
    ]

    def __init__(
        self,
        db_path: str | Path,
        *,
        retry_policy: Optional[RetryPolicy] = None,
        max_steps: int = 10,
        lease_seconds: float = 30.0,
        graph_version: str = "v1",
        custom_nodes: Optional[dict[str, StepFn]] = None,
    ):
        self.db_path = Path(db_path)
        # 教学演示把 3 个存储共用同一个 SQLite 文件，减少运维复杂度；
        # 生产环境中通常会把队列/业务库/Checkpoint 按访问压力与数据所有权拆开。
        self.queue = SQLiteTaskQueue(self.db_path)
        self.checkpoints = SQLiteCheckpointStore(self.db_path)
        self.learning_repo = IdempotentLearningRepository(self.db_path)
        self.retry_policy = retry_policy or RetryPolicy(
            max_attempts=3,
            base_delay_s=0.05,
            factor=2.0,
            max_delay_s=0.5,
            jitter_ratio=0.1,
        )
        self.max_steps = max_steps
        self.lease_seconds = lease_seconds
        self.graph_version = graph_version
        self.nodes: dict[str, StepFn] = self._default_nodes()
        # 允许测试/调用方注入故障节点或包装计数，验证“崩溃后跳过已完成节点”。
        if custom_nodes:
            self.nodes.update(custom_nodes)

    def _default_nodes(self) -> dict[str, StepFn]:
        def analyze_repo(task_id: str, state: dict[str, Any]) -> dict[str, Any]:
            repo = state["repo"]
            return {"repo_summary": f"已分析仓库 {repo}：识别出核心运行时、状态机与持久化层"}

        def extract_knowledge(task_id: str, state: dict[str, Any]) -> dict[str, Any]:
            return {
                "knowledge_map": [
                    "Agent Loop 与执行引擎",
                    "Finite State Machine",
                    "Checkpoint 与 Fault Tolerance",
                    "Durable Execution 与 Replay",
                ]
            }

        def generate_plan(task_id: str, state: dict[str, Any]) -> dict[str, Any]:
            topics = " -> ".join(state["knowledge_map"])
            return {"learning_plan": f"21 天学习 {state['repo']} 路线：{topics}"}

        # 【关键设计】对照手册 5.8 的最佳实践：
        # 人工审批节点保持纯净（不含外部写操作）！
        # 因为恢复时引擎会再次从头进入 `request_approval`，这一次 `state["approval_decision"]` 已有值，
        # 于是顺利返回并推进到独立的副作用节点 `save_plan`。
        def request_approval(task_id: str, state: dict[str, Any]) -> dict[str, Any]:
            if state.get("approval_decision") is None:
                raise ApprovalRequired(
                    {
                        "question": "是否确认并保存该学习计划？",
                        "plan": state["learning_plan"],
                    }
                )
            return {"approved": bool(state["approval_decision"])}

        # 外部业务写入放在审批通过之后的独立节点，且携带稳定幂等键，
        # 即使“写入成功但确认前崩了”，重跑也不会插入重复记录。
        def save_plan(task_id: str, state: dict[str, Any]) -> dict[str, Any]:
            if not state.get("approved"):
                return {"final_result": "学习计划已拒绝，未写入业务表"}
            rec = self.learning_repo.save_learning_plan(
                task_id=task_id,
                plan=state["learning_plan"],
                idempotency_key=f"{task_id}:save_learning_plan",
            )
            return {
                "final_result": "学习计划已确认并幂等保存",
                "record_id": rec.record_id,
                "deduplicated": rec.deduplicated,
            }

        return {
            "analyze_repo": analyze_repo,
            "extract_knowledge": extract_knowledge,
            "generate_plan": generate_plan,
            "request_approval": request_approval,
            "save_plan": save_plan,
        }

    def submit_task(self, task_id: str, repo: str, *, max_attempts: int = 3) -> bool:
        """幂等提交任务，并创建 step=0 的初始 Checkpoint。"""
        created = self.queue.enqueue(task_id, {"repo": repo}, max_attempts=max_attempts)
        # 只有首次创建成功（created=True）才初始化 step=0 的 Checkpoint，
        # 避免重复 submit 请求覆盖或污染已在推进的任务历史。
        if created:
            self.checkpoints.save_checkpoint(
                thread_id=task_id,
                step=0,
                state={"repo": repo, "steps_taken": 0},
                next_nodes=[self.NODE_ORDER[0]],
                graph_version=self.graph_version,
            )
            self.checkpoints.append_event(task_id, "TASK_SUBMITTED", {"repo": repo})
        return created

    def submit_approval(self, task_id: str, approved: bool) -> bool:
        """保存人工审批结果并将 WAITING_INPUT 任务重新入队。"""
        latest = self.checkpoints.load_latest(task_id)
        task = self.queue.get(task_id)
        if latest is None or task is None or task.status != Status.WAITING_INPUT:
            return False

        # 注意顺序：必须【先】把 approval_decision 写入新 Checkpoint，【再】把任务放回 QUEUED！
        # 如果顺序反过来，某个动作很快的 Worker 可能在 Checkpoint 写入前就抢到任务并读到旧状态，
        # 导致又一次挂起回 WAITING_INPUT！
        new_state = dict(latest.state)
        new_state["approval_decision"] = approved
        self.checkpoints.save_checkpoint(
            thread_id=task_id,
            step=latest.step,
            state=new_state,
            next_nodes=latest.next_nodes,  # 保持 next_nodes 仍指向 request_approval
            graph_version=self.graph_version,
            parent_checkpoint_id=latest.checkpoint_id,
        )
        self.checkpoints.append_event(task_id, "APPROVAL_RECEIVED", {"approved": approved})
        return self.queue.resume_waiting(task_id)

    def _next_after(self, node_name: str) -> list[str]:
        idx = self.NODE_ORDER.index(node_name)
        if idx + 1 >= len(self.NODE_ORDER):
            return []
        return [self.NODE_ORDER[idx + 1]]

    def run_once(
        self,
        worker_id: str,
        *,
        crash_after: Optional[str] = None,
        hard_crash: bool = False,
        now: Optional[float] = None,
    ) -> Optional[StepOutcome]:
        """领取一个任务并从最新 Checkpoint 持续推进，直到完成、挂起、失败或模拟崩溃。"""
        task: Optional[TaskRow] = self.queue.claim_next(
            worker_id, lease_seconds=self.lease_seconds, now=now
        )
        if task is None:
            return None

        task_id = task.task_id
        self.checkpoints.append_event(
            task_id,
            "TASK_CLAIMED",
            {"worker_id": worker_id, "attempt": task.attempts, "fencing_token": task.fencing_token},
        )

        # 恢复核心：从数据库读取最新已提交 Checkpoint，而非从第 0 步重新开始。
        latest = self.checkpoints.load_latest(task_id)
        if latest is None:
            latest = self.checkpoints.save_checkpoint(
                thread_id=task_id,
                step=0,
                state={"repo": task.payload["repo"], "steps_taken": 0},
                next_nodes=[self.NODE_ORDER[0]],
                graph_version=self.graph_version,
            )

        state = dict(latest.state)
        next_nodes = list(latest.next_nodes)
        step = latest.step
        parent_cp_id = latest.checkpoint_id
        executed: list[str] = []

        # 记录本次恢复跳过了哪些已完成节点，方便演示和单元测试直接断言恢复语义。
        if next_nodes:
            first_idx = self.NODE_ORDER.index(next_nodes[0])
            skipped = list(self.NODE_ORDER[:first_idx])
        else:
            skipped = list(self.NODE_ORDER)

        try:
            while next_nodes:
                # 确定性预算熔断：一旦步数超限直接抛 BudgetExceededError（不可重试），防止无限循环。
                if state.get("steps_taken", 0) >= self.max_steps:
                    raise BudgetExceededError(f"任务步数超过预算 max_steps={self.max_steps}")

                node_name = next_nodes[0]
                node_fn = self.nodes[node_name]

                # 每次节点开始前发一次心跳：既延长租约，也顺便确认自己没有失去 fencing_token。
                self.queue.heartbeat(
                    task_id, worker_id, task.fencing_token, lease_seconds=self.lease_seconds, now=now
                )

                # 【关键修复点】用 dataclasses.replace 创建带 ApprovalRequired 的局部策略：
                # 这样 execute_with_retry 遇到 ApprovalRequired 时不会误判为临时故障并重试 3 次，
                # 同时也保持了调用方传入的 self.retry_policy 不可变不被污染。
                node_retry_policy = replace(
                    self.retry_policy,
                    non_retryable_types=(*self.retry_policy.non_retryable_types, ApprovalRequired),
                )
                try:
                    # 传 `dict(state)` 副本给节点，防止节点内部直接原地 mutate 状态对象，
                    # 造成节点半途抛异常时主循环的 state 被污染。
                    retry_res = execute_with_retry(
                        lambda _attempt: node_fn(task_id, dict(state)),
                        node_retry_policy,
                    )
                except ApprovalRequired as apr:
                    # 不推进 step 和 next_nodes（仍停留在 request_approval），并释放 Worker 租约。
                    self.checkpoints.append_event(task_id, "WAITING_INPUT", {"node": node_name, "prompt": apr.prompt})
                    self.queue.mark_waiting_input(task_id, worker_id, task.fencing_token, now=now)
                    return StepOutcome(
                        task_id=task_id,
                        status=Status.WAITING_INPUT,
                        executed_nodes=executed,
                        skipped_nodes=skipped,
                        result=apr.prompt,
                    )

                update: dict[str, Any] = retry_res.value  # type: ignore[assignment]
                state.update(update)
                state["steps_taken"] = state.get("steps_taken", 0) + 1
                step += 1
                next_nodes = self._next_after(node_name)

                # 同步持久化 Checkpoint（对应手册 5.5 的 `sync` durability 语义）：
                # 必须在本节点完成后、下一节点开始前落盘，这样下一步崩溃就不会丢掉本步成果。
                cp = self.checkpoints.save_checkpoint(
                    thread_id=task_id,
                    step=step,
                    state=state,
                    next_nodes=next_nodes,
                    graph_version=self.graph_version,
                    parent_checkpoint_id=parent_cp_id,
                )
                parent_cp_id = cp.checkpoint_id
                executed.append(node_name)
                self.checkpoints.append_event(
                    task_id,
                    "NODE_COMPLETED",
                    {
                        "node": node_name,
                        "step": step,
                        "cp": cp.checkpoint_id,
                        "attempts": retry_res.attempts,
                    },
                )

                if crash_after == node_name:
                    self.checkpoints.append_event(task_id, "WORKER_CRASHED", {"after": node_name, "worker_id": worker_id})
                    if hard_crash:
                        # 为什么用 `os._exit(1)` 而不是 `sys.exit(1)`？
                        # `sys.exit()` 会触发 finally/清理逻辑并被外层 `except Exception/BaseException` 影响；
                        # `os._exit(1)` 直接终止进程，不跑任何清理代码，最接近真实的 `kill -9` 或机器断电！
                        print(f"[模拟进程崩溃] os._exit(1) after {node_name}", file=sys.stderr, flush=True)
                        os._exit(1)
                    raise RuntimeError(f"模拟 Worker 崩溃于节点 {node_name} 完成后")

            self.queue.complete(task_id, worker_id, task.fencing_token, state, now=now)
            self.checkpoints.append_event(task_id, "TASK_SUCCEEDED", {"steps_taken": state["steps_taken"]})
            return StepOutcome(
                task_id=task_id,
                status=Status.SUCCEEDED,
                executed_nodes=executed,
                skipped_nodes=skipped,
                result=state,
            )

        except NonRetryableError as exc:
            # 不可重试错误（如步数超预算）：fatal=True 直接转 FAILED，避免无意义重试。
            status = self.queue.fail_or_requeue(
                task_id, worker_id, task.fencing_token, str(exc), fatal=True, now=now
            )
            self.checkpoints.append_event(task_id, "TASK_FAILED", {"error": str(exc), "fatal": True})
            return StepOutcome(task_id=task_id, status=status, executed_nodes=executed, skipped_nodes=skipped)
        except Exception as exc:  # noqa: BLE001
            # 暂时性故障（或模拟崩溃异常）：fatal=False 放回队列等待其他 Worker 从最新 Checkpoint 接管。
            status = self.queue.fail_or_requeue(
                task_id, worker_id, task.fencing_token, str(exc), retry_delay_s=0.0, fatal=False, now=now
            )
            self.checkpoints.append_event(task_id, "TASK_REQUEUED_OR_FAILED", {"error": str(exc), "status": status.value})
            return StepOutcome(task_id=task_id, status=status, executed_nodes=executed, skipped_nodes=skipped)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Mini Workflow Engine CLI 跨进程恢复实验")
    parser.add_argument("action", choices=["start", "run", "approve", "status"])
    parser.add_argument("--db", default="data/mini_engine.db")
    parser.add_argument("--task-id", default="learning-001")
    parser.add_argument("--repo", default="langchain-ai/langgraph")
    parser.add_argument("--worker-id", default=f"worker-{os.getpid()}")
    parser.add_argument("--crash-after", default=None)
    parser.add_argument("--hard-crash", action="store_true")
    parser.add_argument("--decision", default="true", choices=["true", "false"])
    args = parser.parse_args()

    engine = MiniWorkflowEngine(args.db, lease_seconds=5.0)

    if args.action == "start":
        created = engine.submit_task(args.task_id, args.repo)
        print(f"submit_task({args.task_id}) created={created}, db={args.db}")
    elif args.action == "run":
        outcome = engine.run_once(
            args.worker_id,
            crash_after=args.crash_after,
            hard_crash=args.hard_crash,
        )
        print("run_once:", outcome)
    elif args.action == "approve":
        ok = engine.submit_approval(args.task_id, approved=(args.decision == "true"))
        print(f"submit_approval({args.task_id}, approved={args.decision}) -> {ok}")
    elif args.action == "status":
        task = engine.queue.get(args.task_id)
        cp = engine.checkpoints.load_latest(args.task_id)
        events = engine.checkpoints.list_events(args.task_id)
        print("Task:", task)
        print("Latest Checkpoint:", cp)
        print(f"Events ({len(events)}):")
        for ev in events:
            print(f"  [{ev.event_id}] {ev.event_type}: {ev.payload}")


if __name__ == "__main__":
    _main()
