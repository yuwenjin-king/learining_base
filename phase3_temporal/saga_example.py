"""Day 19：Saga 补偿模式模拟器（跨服务副作用逆序幂等补偿）。

对应手册 8.4：
    创建学习任务 -> 创建分析资源 -> 上传产物 -> 发布学习计划（失败）
    触发逆序补偿：清理上传产物 -> 释放分析资源 -> 标记学习任务失败

要点：
- 补偿不是数据库自动回滚，而是独立的业务操作；
- 每个补偿操作都应尽量幂等（重复补偿不会出错）；
- 不可逆操作应放到最后或经过人工审批。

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
            completed.append(step)
        except Exception as exc:  # noqa: BLE001
            logs.append(f"[FAILED]  {step.name}: {exc} -> 开始逆序补偿")
            for done_step in reversed(completed):
                try:
                    logs.append(f"[COMPENSATE] {done_step.name}")
                    done_step.compensate()
                except Exception as comp_exc:  # noqa: BLE001
                    # 补偿本身也可能失败：生产环境应重试并告警转人工
                    logs.append(f"[COMPENSATE_ERROR] {done_step.name}: {comp_exc}")
            return False
    return True


def main() -> None:
    infra = MockInfra()
    task_id = "gh-saga-001"

    def fail_publish() -> None:
        raise RuntimeError("发布服务返回 500：配额或网络故障")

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
