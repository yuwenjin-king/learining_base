"""Day 16：Temporal Event History 与 Deterministic Replay 原理模拟器（无需安装 Temporal）。

演示手册 6.5 & 6.6：
1. 首次运行：Workflow 按顺序调度 analyze_repo -> generate_plan -> save_plan，并将结果记录进 Event History；
2. 模拟 Worker 崩溃并重启：新 Worker 从头 Replay Workflow 函数，命中历史记录的 Activity 直接复用结果，不会重新执行 Activity；
3. 反例演示：如果在 Workflow 中直接调用 random 或修改了编排顺序（非确定性），Replay 立刻抛出 NonDeterminismError！

运行方式：
    python3 phase3_temporal/replay_simulator.py
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable


class NonDeterminismError(RuntimeError):
    """Replay 生成的命令与历史事件不一致时抛出（模拟 Temporal 的非确定性保护）。"""


@dataclass(frozen=True)
class HistoryEvent:
    event_id: int
    kind: str  # ACTIVITY_COMPLETED | SIGNAL_RECEIVED
    name: str
    payload: Any


@dataclass
class WorkflowContext:
    history: list[HistoryEvent] = field(default_factory=list)
    cursor: int = 0
    activity_registry: dict[str, Callable[..., Any]] = field(default_factory=dict)
    activity_exec_counts: dict[str, int] = field(default_factory=dict)
    replayed_activities: list[str] = field(default_factory=list)

    def execute_activity(self, name: str, *args: Any) -> Any:
        if self.cursor < len(self.history):
            ev = self.history[self.cursor]
            if ev.kind != "ACTIVITY_COMPLETED" or ev.name != name:
                raise NonDeterminismError(
                    f"Replay 在 event_id={ev.event_id} 处发生非确定性冲突："
                    f"历史记录为 ({ev.kind}, {ev.name})，但当前代码请求执行 ({name})"
                )
            self.cursor += 1
            self.replayed_activities.append(name)
            return ev.payload

        # 未命中历史：真正调用外部 Activity，并追加持久化 Event History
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


def learning_workflow_v1(ctx: WorkflowContext, repo: str, *, crash_before_save: bool = False) -> str:
    summary = ctx.execute_activity("analyze_repo", repo)
    plan = ctx.execute_activity("generate_plan", summary)
    if crash_before_save:
        raise RuntimeError("模拟 Worker 在 save_plan 前崩溃！")
    return ctx.execute_activity("save_plan", plan)


def buggy_nondeterministic_workflow(ctx: WorkflowContext, repo: str) -> str:
    # 反例：Workflow 里直接使用了普通随机数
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
