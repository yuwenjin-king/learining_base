"""Day 15：Temporal Worker 启动脚本。"""

from __future__ import annotations

import asyncio

from temporalio.client import Client
from temporalio.worker import Worker

from activities import analyze_repo, generate_plan, save_plan
from workflows import LearningWorkflow

TASK_QUEUE = "learning-queue"


async def main() -> None:
    client = await Client.connect("localhost:7233")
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
