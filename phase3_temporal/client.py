"""Day 15 & Day 18：Temporal Client 操作脚本（start / query / approve / update / result）。

运行示例：
    python3 phase3_temporal/client.py start langchain-ai/langgraph
    python3 phase3_temporal/client.py query
    python3 phase3_temporal/client.py approve
"""

from __future__ import annotations

import asyncio
import sys

from temporalio.client import Client

from worker import TASK_QUEUE
from workflows import LearningWorkflow

WORKFLOW_ID = "learning-workflow-001"


async def main() -> None:
    if len(sys.argv) < 2:
        print("用法: python3 phase3_temporal/client.py <start|query|approve|reject|update-approve> [repo]")
        raise SystemExit(1)

    action = sys.argv[1]
    client = await Client.connect("localhost:7233")

    if action == "start":
        repo = sys.argv[2] if len(sys.argv) >= 3 else "langchain-ai/langgraph"
        handle = await client.start_workflow(
            LearningWorkflow.run,
            repo,
            id=WORKFLOW_ID,
            task_queue=TASK_QUEUE,
        )
        print(f"Started workflow_id={handle.id}, run_id={handle.result_run_id}")
        return

    handle = client.get_workflow_handle(WORKFLOW_ID)
    if action == "query":
        print("Status:", await handle.query(LearningWorkflow.get_status))
    elif action == "approve":
        await handle.signal(LearningWorkflow.approve, True)
        print("Result:", await handle.result())
    elif action == "reject":
        await handle.signal(LearningWorkflow.approve, False)
        print("Result:", await handle.result())
    elif action == "update-approve":
        resp = await handle.execute_update(LearningWorkflow.submit_decision, True)
        print("Update response:", resp)
        print("Result:", await handle.result())
    else:
        raise SystemExit(f"未知操作: {action}")


if __name__ == "__main__":
    asyncio.run(main())
