"""Day 15 & Day 17：Temporal Activities 示例（外部 I/O、Heartbeat、可重试/不可重试错误）。

对应手册 7.2 & 8.1 & 8.3。
注意：运行前需安装 `temporalio`（参见 phase3_temporal/README.md）。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from temporalio import activity
from temporalio.exceptions import ApplicationError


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
        # 校验失败属于不可重试错误，避免无意义重试浪费配额
        raise ApplicationError(f"非法仓库名称: {repo!r}", non_retryable=True)

    # 演示长任务分阶段发送 Heartbeat，携带恢复进度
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
    # 模拟第 1 次尝试遭遇暂时性故障，验证 Temporal 自动退避重试
    attempt_key = summary
    if attempt_key not in _TRANSIENT_FAIL_ONCE:
        _TRANSIENT_FAIL_ONCE.add(attempt_key)
        raise RuntimeError("模拟 LLM API 暂时返回 503，等待 Temporal 重试")
    return f"21-day learning plan based on: {summary}"


@activity.defn
async def save_plan(inp: SavePlanInput) -> str:
    # 幂等键保护：防止 Activity 重试产生重复记录
    idem_key = f"{inp.task_id}:save_learning_plan"
    if idem_key in _SIMULATED_DB:
        return f"Already saved (idempotent): {_SIMULATED_DB[idem_key]}"
    _SIMULATED_DB[idem_key] = inp.plan
    return f"Saved ({idem_key}): {inp.plan}"
