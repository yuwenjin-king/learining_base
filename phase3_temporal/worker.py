"""Day 15：Temporal Worker 启动脚本。

【为什么 Worker 要和 Client、Temporal Server 分成独立进程？】（对应手册 6.2）
在 Temporal 架构里：
- **Temporal Server**（Frontend / History / Matching）：只负责持久化事件历史、维护定时器与路由任务，
  **完全不运行你的业务 Python 代码**；
- **Worker**（本文件）：由你自己部署和水平扩缩容！它主动长轮询 `TASK_QUEUE`，领取并执行
  `workflows` 编排逻辑和 `activities` 真实业务操作；
- **Client**（`client.py`）：只负责提交任务、发 Signal/Update、查 Query。

这样解耦的好处是：
1. 你重启/发版/扩缩容 Worker 时，正在等待审批或排队的任务绝不会丢失；
2. 可以按资源特征拆分队列（例如普通 I/O Worker 和高配 GPU/Sandbox Worker 各自监听不同 Task Queue）。
"""

from __future__ import annotations

import asyncio

from temporalio.client import Client
from temporalio.worker import Worker

from activities import analyze_repo, generate_plan, save_plan
from workflows import LearningWorkflow

# 抽成常量供 worker.py 与 client.py 共同引用，防止两边手误写错队列名导致任务永远没人领。
TASK_QUEUE = "learning-queue"


async def main() -> None:
    # 连接本地 `temporal server start-dev` 启动的 gRPC 入口（默认 7233；Web UI 在 8233）。
    client = await Client.connect("localhost:7233")
    # 显式注册本 Worker 能够执行的 Workflow 与 Activity 清单：
    # Temporal 不会自动扫描目录，因为多 Worker 架构下不同机器可能承担不同角色。
    worker = Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[LearningWorkflow],
        activities=[analyze_repo, generate_plan, save_plan],
    )
    print(f"Temporal Worker listening on task_queue={TASK_QUEUE!r} ...")
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
