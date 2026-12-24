"""Day 15 & Day 17：Temporal Activities 示例（外部 I/O、Heartbeat、可重试/不可重试错误）。

【为什么要把这些函数单独放进 `activities.py`？】（对应手册 6.4 & 7.2 & 8.1 & 8.3）
在 Temporal 中有一条铁律：**所有非确定性、外部 I/O、可能失败的操作都必须放进 Activity！**
- 调 GitHub API / 扫文件系统 -> Activity（`analyze_repo`）
- 调 LLM 生成学习计划 -> Activity（`generate_plan`）
- 写业务数据库 -> Activity（`save_plan`）

好处：
1. Activity 的返回值会被持久化进 Event History，Workflow Replay 时直接复用，不会重复调 LLM；
2. 每个 Activity 独立享有重试策略、超时上限与心跳检测；
3. Activity 允许正常写 `async` I/O、用随机数、读当前时间，不受 Workflow 确定性沙箱限制。

注意：运行前需安装 `temporalio`（参见 phase3_temporal/README.md）。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from temporalio import activity
from temporalio.exceptions import ApplicationError


# 为什么用一个 dataclass 封装 SavePlanInput，而不是直接传多个位置参数 `(task_id, plan)`？
# Temporal 官方最佳实践：Activity/Workflow 参数用结构体（dataclass）封装。
# 以后想新增字段（如 `author: str = "system"`）时，不会破坏正在运行中的旧版本任务序列化兼容性！
@dataclass
class SavePlanInput:
    task_id: str
    plan: str


# 仅用于本地教学演示的进程内模拟状态（生产环境应使用 PostgreSQL UNIQUE 约束）
_SIMULATED_DB: dict[str, str] = {}
_TRANSIENT_FAIL_ONCE: set[str] = set()


@activity.defn
async def analyze_repo(repo: str) -> str:
    if not repo or "/" not in repo:
        # 【关键设计】`non_retryable=True`：
        # 仓库名格式错了属于确定性业务错误，重试 3 次还是错；
        # 显式标为不可重试，Temporal 会立刻终止重试并把错误交回 Workflow，节省延迟与配额。
        raise ApplicationError(f"非法仓库名称: {repo!r}", non_retryable=True)

    # 【长任务的心跳与断点续传】
    # 如果分析仓库需要 20 分钟，只靠 `start_to_close_timeout` 无法尽早发现 Worker 已经卡死/断网。
    # 定期调用 `activity.heartbeat(idx + 1)` 有两个作用：
    # 1. 告诉 Temporal Server“我还活着”（否则触发 heartbeat_timeout 提前转移给健康 Worker）；
    # 2. 携带当前进度 `idx + 1`：下次重试接管时可通过 `heartbeat_details` 从上次中断阶段继续！
    stages = ["clone_metadata", "scan_modules", "build_dependency_graph"]
    start_idx = 0
    details = activity.info().heartbeat_details
    if details:
        start_idx = int(details[0])

    for idx in range(start_idx, len(stages)):
        activity.heartbeat(idx + 1)
        await asyncio.sleep(0.05)

    return f"Architecture analysis of {repo} (completed stages: {', '.join(stages)})"


@activity.defn
async def generate_plan(summary: str) -> str:
    # 故意模拟第 1 次遭遇暂时性 503 故障（未标 non_retryable），
    # 让你在 Temporal Web UI 中直观看到 Attempt 1 失败 -> 指数退避 -> Attempt 2 自动成功！
    attempt_key = summary
    if attempt_key not in _TRANSIENT_FAIL_ONCE:
        _TRANSIENT_FAIL_ONCE.add(attempt_key)
        raise RuntimeError("模拟 LLM API 暂时返回 503，等待 Temporal 重试")
    return f"21-day learning plan based on: {summary}"


@activity.defn
async def save_plan(inp: SavePlanInput) -> str:
    # 为什么 Activity 里还要自己做幂等键校验？
    # 因为 Temporal 对 Activity 也是 at-least-once 语义：如果写完外部库但在向 Server 报告完成前崩溃，
    # Temporal 会再次调度 `save_plan`；稳定键 `{task_id}:save_learning_plan` 确保不产生重复业务记录！
    idem_key = f"{inp.task_id}:save_learning_plan"
    if idem_key in _SIMULATED_DB:
        return f"Already saved (idempotent): {_SIMULATED_DB[idem_key]}"
    _SIMULATED_DB[idem_key] = inp.plan
    return f"Saved ({idem_key}): {inp.plan}"
