"""Day 19：Saga 补偿模式模拟器（跨服务副作用逆序幂等补偿）。

【为什么不能靠一个 `try ... except: db.rollback()`？】（对应手册 8.4）
在一个真实 Agent 学习任务里，步骤往往跨越多个独立系统：
    1. 在业务数据库创建任务记录；
    2. 在容器/云平台申请代码分析 Sandbox 资源；
    3. 把分析产物上传到对象存储（S3/OSS）；
    4. 调用发布服务对外发布学习计划。
这些系统之间**不存在统一的 ACID 数据库事务**！一旦第 4 步失败，前 3 步的副作用已经真实落地，
如果不做清理，Sandbox 会一直烧钱、对象存储会留下垃圾文件、任务表会永远卡在中间态。

【Saga 模式的核心设计原则】
1. **成对注册**：每执行一个正向动作（`action`），就在栈里登记它对应的逆向补偿操作（`compensate`）；
2. **逆序补偿（`reversed(completed)`）**：按后进先出顺序撤销（先删产物 -> 再放沙箱 -> 最后标记任务失败），
   因为后面的步骤可能依赖前面的资源先存在；
3. **只补偿“已完成”的步骤**：失败步骤自身及未执行步骤不盲目补偿（真实系统里若第 4 步结果未知，应先查证！）；
4. **补偿自身也可能失败且应幂等**：即使单个补偿抛错，也不能 `break` 中断后续补偿，而是记录告警/重试并继续清理剩余资源。

运行方式：
    python3 phase3_temporal/saga_example.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class SagaStep:
    name: str
    action: Callable[[], None]
    compensate: Callable[[], None]


@dataclass
class MockInfra:
    tasks: set[str] = field(default_factory=set)
    sandboxes: set[str] = field(default_factory=set)
    artifacts: set[str] = field(default_factory=set)
    published: set[str] = field(default_factory=set)
    failed_tasks: set[str] = field(default_factory=set)
    logs: list[str] = field(default_factory=list)


def run_saga(steps: list[SagaStep], logs: list[str]) -> bool:
    completed: list[SagaStep] = []
    for step in steps:
        try:
            logs.append(f"[EXECUTE] {step.name}")
            step.action()
            # 只有 action 成功返回后才压入 completed 栈，确保逆序补偿只覆盖已落地的步骤。
            completed.append(step)
        except Exception as exc:  # noqa: BLE001
            logs.append(f"[FAILED]  {step.name}: {exc} -> 开始逆序补偿")
            # 逆序执行补偿：先回收依赖方，再回收被依赖方。
            for done_step in reversed(completed):
                try:
                    logs.append(f"[COMPENSATE] {done_step.name}")
                    done_step.compensate()
                except Exception as comp_exc:  # noqa: BLE001
                    # 关键设计：单个补偿失败不能中断循环，否则后续已申请资源永远泄漏！
                    # 在生产 Temporal 中，通常把每个 compensate 写成带 RetryPolicy 的 Activity，
                    # 失败自动退避重试，最终失败则发告警转人工兜底。
                    logs.append(f"[COMPENSATE_ERROR] {done_step.name}: {comp_exc}")
            return False
    return True


def main() -> None:
    infra = MockInfra()
    task_id = "gh-saga-001"

    def fail_publish() -> None:
        raise RuntimeError("发布服务返回 500：配额或网络故障")

    # 注意所有补偿都使用 `set.discard(...)` 而非 `set.remove(...)`：
    # `discard` 在元素已不存在时不会抛 KeyError，这正体现了“补偿操作应当幂等”的设计要求！
    # 同时不可逆动作（如发布通知/扣费）应尽量放到最后一步或先经过人工审批。
    steps = [
        SagaStep(
            name="create_learning_task",
            action=lambda: infra.tasks.add(task_id),
            compensate=lambda: (infra.tasks.discard(task_id), infra.failed_tasks.add(task_id)),
        ),
        SagaStep(
            name="allocate_sandbox",
            action=lambda: infra.sandboxes.add(f"sb-{task_id}"),
            compensate=lambda: infra.sandboxes.discard(f"sb-{task_id}"),
        ),
        SagaStep(
            name="upload_analysis_artifact",
            action=lambda: infra.artifacts.add(f"s3://artifacts/{task_id}.json"),
            compensate=lambda: infra.artifacts.discard(f"s3://artifacts/{task_id}.json"),
        ),
        SagaStep(
            name="publish_learning_plan",
            action=fail_publish,
            compensate=lambda: infra.published.discard(task_id),
        ),
    ]

    ok = run_saga(steps, infra.logs)
    print(f"Saga 是否成功: {ok}")
    for line in infra.logs:
        print(" ", line)
    print(f"最终状态: tasks={infra.tasks}, sandboxes={infra.sandboxes}, artifacts={infra.artifacts}, failed={infra.failed_tasks}")


if __name__ == "__main__":
    main()
