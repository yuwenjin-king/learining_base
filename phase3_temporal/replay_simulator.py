"""Day 16：Temporal Event History 与 Deterministic Replay 原理模拟器（无需安装 Temporal）。

【为什么要先写一个 100 行纯 Python 模拟器再学 Temporal？】
初学者看 Temporal 最容易困惑的两句话是：
1. “Worker 崩了重启后，Workflow 函数明明从第一行重新执行了一遍，为什么之前的 LLM/数据库操作不会再跑？”
2. “为什么不能在 Workflow 里直接写 `random.random()`、`datetime.now()` 或调 LLM？”

看完这个模拟器你就彻底通透了——Temporal 的恢复机制和 LangGraph 的 **Snapshot（存结果快照）** 不同，
它本质上是 **Event Sourcing + Deterministic Replay（存事件日志 + 确定性重放）**：
- `Workflow` 是编排逻辑，每次调用 `execute_activity(name)` 时，先看游标 `cursor` 是否落在历史里：
  - **命中历史且名字匹配**：直接把历史里记下的返回值喂回函数，**绝不真正执行 Activity**；
  - **历史与当前请求的 Activity 名字对不上**：说明代码是非确定性的（或升级破坏了兼容性），
    立刻抛 `NonDeterminismError` 熔断，防止状态错乱！
  - **超出历史末尾**：说明走到了新进度，真正调用外部 Activity，并把结果追加进持久化 Event History。

运行方式：
    python3 phase3_temporal/replay_simulator.py
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable


class NonDeterminismError(RuntimeError):
    """Replay 生成的命令与历史事件不一致时抛出（模拟 Temporal 的非确定性保护）。"""


# 每一条历史事件都是不可变的（frozen=True）：
# Event History 在真实 Temporal 中也是严格 Append-only（只追加，不改写旧事件）。
@dataclass(frozen=True)
class HistoryEvent:
    event_id: int
    kind: str  # ACTIVITY_COMPLETED | SIGNAL_RECEIVED
    name: str
    payload: Any


@dataclass
class WorkflowContext:
    history: list[HistoryEvent] = field(default_factory=list)
    cursor: int = 0  # 当前重放到第几条历史事件
    activity_registry: dict[str, Callable[..., Any]] = field(default_factory=dict)
    activity_exec_counts: dict[str, int] = field(default_factory=dict)
    replayed_activities: list[str] = field(default_factory=list)

    def execute_activity(self, name: str, *args: Any) -> Any:
        # 分支 1：游标仍在历史范围内 -> 处于 Replay 模式
        if self.cursor < len(self.history):
            ev = self.history[self.cursor]
            # 确定性校验：如果当初第 1 步记的是 quick_scan_repo，重放时却要求执行 analyze_repo，
            # 说明 Workflow 编排路径发生了分叉，后面的结果全部不可信，必须立刻拒绝继续！
            if ev.kind != "ACTIVITY_COMPLETED" or ev.name != name:
                raise NonDeterminismError(
                    f"Replay 在 event_id={ev.event_id} 处发生非确定性冲突："
                    f"历史记录为 ({ev.kind}, {ev.name})，但当前代码请求执行 ({name})"
                )
            self.cursor += 1
            self.replayed_activities.append(name)
            # 核心奥秘：直接返回历史记录中的 payload，不调用 registry[name]！
            return ev.payload

        # 分支 2：游标已追平历史末尾 -> 真正执行新的外部副作用 Activity，并持久化记录结果
        fn = self.activity_registry[name]
        self.activity_exec_counts[name] = self.activity_exec_counts.get(name, 0) + 1
        result = fn(*args)
        self.history.append(
            HistoryEvent(
                event_id=len(self.history) + 1,
                kind="ACTIVITY_COMPLETED",
                name=name,
                payload=result,
            )
        )
        self.cursor += 1
        return result


# 注意观察：Workflow 函数本身看起来就是普通的顺序代码，但只要把所有外部 I/O 都包在
# `ctx.execute_activity(...)` 里，它在任何位置崩溃都能被无损重放重建出 `summary` 与 `plan` 局部变量。
def learning_workflow_v1(ctx: WorkflowContext, repo: str, *, crash_before_save: bool = False) -> str:
    summary = ctx.execute_activity("analyze_repo", repo)
    plan = ctx.execute_activity("generate_plan", summary)
    if crash_before_save:
        raise RuntimeError("模拟 Worker 在 save_plan 前崩溃！")
    return ctx.execute_activity("save_plan", plan)


def buggy_nondeterministic_workflow(ctx: WorkflowContext, repo: str) -> str:
    # ❌ 经典反例：在 Workflow 里直接调用普通随机数（同理：直接调 LLM、直接读 datetime.now() 都会中招）！
    # 第一次跑和重启 Replay 跑走进了不同的 if/else 分支，命令序列立刻对不上 Event History。
    if random.random() > 0.5:
        summary = ctx.execute_activity("analyze_repo", repo)
    else:
        summary = ctx.execute_activity("quick_scan_repo", repo)
    return ctx.execute_activity("generate_plan", summary)


def _registry() -> dict[str, Callable[..., Any]]:
    return {
        "analyze_repo": lambda repo: f"summary({repo})",
        "quick_scan_repo": lambda repo: f"quick({repo})",
        "generate_plan": lambda summary: f"14-day plan from [{summary}]",
        "save_plan": lambda plan: f"SAVED: {plan}",
    }


def main() -> None:
    exec_counts: dict[str, int] = {}
    registry = _registry()

    print("=== 1. 首次执行（在 save_plan 前模拟 Worker 崩溃）===")
    ctx1 = WorkflowContext(activity_registry=registry, activity_exec_counts=exec_counts)
    try:
        learning_workflow_v1(ctx1, "langchain-ai/langgraph", crash_before_save=True)
    except RuntimeError as exc:
        print(f"  {exc}")
    print(f"  已持久化 Event History ({len(ctx1.history)} 条):", ctx1.history)
    print(f"  Activity 实际执行次数: {exec_counts}")

    print("\n=== 2. 新 Worker 接管，基于同一份 Event History 进行 Replay ===")
    # 模拟“全新 Worker 进程”：内存变量全空，只有从 Temporal Server 拉回的 ctx1.history！
    # 共享 exec_counts 只是为了统计两任 Worker 合计真正调用了多少次外部 Activity。
    ctx2 = WorkflowContext(
        history=list(ctx1.history),
        activity_registry=registry,
        activity_exec_counts=exec_counts,
    )
    final = learning_workflow_v1(ctx2, "langchain-ai/langgraph", crash_before_save=False)
    print(f"  最终结果: {final}")
    print(f"  Replay 复用了（未重跑）的 Activity: {ctx2.replayed_activities}")
    print(f"  Activity 总实际执行次数（analyze/generate 仍为 1 次！）: {exec_counts}")

    print("\n=== 3. 反例：Workflow 含随机分支导致 NonDeterminismError ===")
    random.seed(1)  # 第一次 random() = 0.134 -> quick_scan_repo
    nd_ctx1 = WorkflowContext(activity_registry=registry)
    buggy_nondeterministic_workflow(nd_ctx1, "temporalio/temporal")

    random.seed(2)  # 重放时 random() = 0.956 -> analyze_repo（历史不匹配！）
    nd_ctx2 = WorkflowContext(history=list(nd_ctx1.history), activity_registry=registry)
    try:
        buggy_nondeterministic_workflow(nd_ctx2, "temporalio/temporal")
    except NonDeterminismError as exc:
        print(f"  [拦截成功] {exc}")


if __name__ == "__main__":
    main()
