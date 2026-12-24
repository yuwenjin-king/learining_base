"""Day 15 & Day 18：Temporal Workflow 示例（Signal + Query + Update + 超时与重试分层）。

【为什么 Workflow 代码看起来和普通业务类不一样？】（对应手册 6.3, 6.6, 7.3, 8.3）
Temporal 会在 Worker 内存被回收/进程重启后，通过重放 Event History 来重建这个 `LearningWorkflow` 对象。
因此本文件展示了 4 个核心工程习惯：
1. **沙箱导入隔离**：`with workflow.unsafe.imports_passed_through():`；
2. **三种消息原语各司其职**：
   - `Signal`（异步通知，无返回值）：适合只管发审批决定；
   - `Update`（同步校验 + 返回值）：适合前端想立刻知道“这笔审批被接受了还是因过期/重复被忽略”；
   - `Query`（纯只读查询）：适合前端轮询当前进度阶段，绝对不能在 Query 里改状态！
3. **非阻塞持久化等待**：`await workflow.wait_condition(..., timeout=...)`；
   等待 24 小时审批期间，业务 Worker 完全不占用线程/CPU（状态与定时器都在 Temporal Server 持久化）。
4. **超时与重试分层**：`start_to_close_timeout` / `schedule_to_close_timeout` / `heartbeat_timeout` / `RetryPolicy`。
"""

from __future__ import annotations

from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

# 为什么必须写 `with workflow.unsafe.imports_passed_through():`？
# Temporal Python SDK 默认会在确定性沙箱里重新加载 Workflow 模块依赖，防止第三方库私自执行非确定性操作。
# 而 `activities.py` 里面包含 I/O 与引用，这里仅用来拿函数签名/类型定义，并不直接执行它的实现，
# 所以显式声明“直接透传导入，不必放进沙箱隔离重载”。
with workflow.unsafe.imports_passed_through():
    from activities import SavePlanInput, analyze_repo, generate_plan, save_plan


@workflow.defn
class LearningWorkflow:
    def __init__(self) -> None:
        # 这些实例字段就是 Workflow 的逻辑状态：
        # 哪怕 Worker 崩溃重启，Temporal 也会靠 Replay 事件历史把它们一模一样重建出来。
        self._phase: str = "INIT"
        self._plan: str | None = None
        self._approved: bool | None = None

    @workflow.signal
    def approve(self, decision: bool) -> None:
        # 幂等保护：审批只采纳第一次决定，防止用户连点两次导致批准后又被覆盖为拒绝。
        if self._approved is None:
            self._approved = decision

    @workflow.update
    def submit_decision(self, decision: bool) -> str:
        """Update 与 Signal 的区别：调用方可以同步拿到校验与受理结果。"""
        # 例如前端点击“批准”按钮时，如果任务还没到 WAITING_APPROVAL 或已被他人处理，
        # Update 可以立即告诉调用方具体原因，而不像 Signal 那样只能“发后不管”。
        if self._phase != "WAITING_APPROVAL":
            return f"Ignored: current phase is {self._phase}"
        if self._approved is not None:
            return f"Already decided: approved={self._approved}"
        self._approved = decision
        return f"Accepted: approved={decision}"

    @workflow.query
    def get_status(self) -> dict[str, str | bool | None]:
        # Query 必须保持纯只读，严禁修改 self._phase 等状态或触发 Activity。
        return {
            "phase": self._phase,
            "plan": self._plan,
            "approved": self._approved,
        }

    @workflow.run
    async def run(self, repo: str) -> str:
        # 超时分层设计（对应手册 8.3）：
        # - start_to_close_timeout (2m)：单次尝试执行上限（防单次 LLM 请求卡死）；
        # - schedule_to_close_timeout (10m)：包含排队 + 全部重试在内的总上限（守住整体 SLA）；
        # - heartbeat_timeout (30s)：长任务 30 秒没心跳就判失效并重新调度，不必傻等满 2 分钟！
        # - retry_policy：指数退避 1s -> 2s -> 4s... 最多 30s，最多尝试 3 次。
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
            # 这里使用的是 Temporal 提供的持久化条件等待 + 持久化 Timer（不是 Python asyncio.sleep！）。
            # 就算期间重启 10 次 Worker，24 小时超时计时器依然精准生效。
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
        # 为什么传 `workflow.info().workflow_id` 给 save_plan，而不是在 Workflow 里自己生成 uuid？
        # 1. Workflow ID 是稳定且具有业务语义的标识；
        # 2. 在 Workflow 里生成随机 uuid 会破坏 Replay 确定性！
        wf_id = workflow.info().workflow_id
        result = await workflow.execute_activity(
            save_plan,
            SavePlanInput(task_id=wf_id, plan=self._plan),
            **activity_options,
        )
        self._phase = "COMPLETED"
        return result
