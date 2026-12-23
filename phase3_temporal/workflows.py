"""Day 15 & Day 18：Temporal Workflow 示例（Signal + Query + Update + 超时与重试分层）。

对应手册 7.3 & 8.3 & 第 10 章集成模式。
要点：
1. Workflow 代码必须保持确定性，所有 LLM/API/DB 操作都放进 Activity；
2. 使用 `workflow.wait_condition(..., timeout=...)` 持久化等待人工审批，不占用 Worker 线程；
3. 支持 Query 查询当前进度、Signal 异步批准、Update 同步校验并返回结果。
"""

from __future__ import annotations

from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from activities import SavePlanInput, analyze_repo, generate_plan, save_plan


@workflow.defn
class LearningWorkflow:
    def __init__(self) -> None:
        self._phase: str = "INIT"
        self._plan: str | None = None
        self._approved: bool | None = None

    @workflow.signal
    def approve(self, decision: bool) -> None:
        if self._approved is None:
            self._approved = decision

    @workflow.update
    def submit_decision(self, decision: bool) -> str:
        """Update 与 Signal 的区别：调用方可以同步拿到校验结果。"""
        if self._phase != "WAITING_APPROVAL":
            return f"Ignored: current phase is {self._phase}"
        if self._approved is not None:
            return f"Already decided: approved={self._approved}"
        self._approved = decision
        return f"Accepted: approved={decision}"

    @workflow.query
    def get_status(self) -> dict[str, str | bool | None]:
        return {
            "phase": self._phase,
            "plan": self._plan,
            "approved": self._approved,
        }

    @workflow.run
    async def run(self, repo: str) -> str:
        activity_options = {
            "start_to_close_timeout": timedelta(minutes=2),
            "schedule_to_close_timeout": timedelta(minutes=10),
            "heartbeat_timeout": timedelta(seconds=30),
            "retry_policy": RetryPolicy(
                initial_interval=timedelta(seconds=1),
                backoff_coefficient=2.0,
                maximum_interval=timedelta(seconds=30),
                maximum_attempts=3,
            ),
        }

        self._phase = "ANALYZING"
        summary = await workflow.execute_activity(analyze_repo, repo, **activity_options)

        self._phase = "PLANNING"
        self._plan = await workflow.execute_activity(generate_plan, summary, **activity_options)

        self._phase = "WAITING_APPROVAL"
        try:
            await workflow.wait_condition(
                lambda: self._approved is not None,
                timeout=timedelta(hours=24),
            )
        except TimeoutError:
            self._phase = "EXPIRED"
            return "Approval timed out after 24h"

        if not self._approved:
            self._phase = "REJECTED"
            return "Rejected"

        self._phase = "SAVING"
        wf_id = workflow.info().workflow_id
        result = await workflow.execute_activity(
            save_plan,
            SavePlanInput(task_id=wf_id, plan=self._plan),
            **activity_options,
        )
        self._phase = "COMPLETED"
        return result
