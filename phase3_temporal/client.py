"""Day 15 & Day 18：Temporal Client 操作脚本（start / query / approve / update / result）。

【为什么这里用 `start_workflow` 而不是 `execute_workflow`？】
- `execute_workflow` 会一直阻塞等待整个流程跑完（对于需要等待几小时人工审批的任务完全不合适！）；
- `start_workflow` 只要 Temporal Server 成功持久化启动事件就立刻返回 `handle`（拿到 `workflow_id` 和 `run_id`），
  之后任何时间、任何进程都可以凭稳定的业务 `WORKFLOW_ID` 重新拿到句柄执行 `query / signal / update`。

运行示例：
    python3 phase3_temporal/client.py start langchain-ai/langgraph
    python3 phase3_temporal/client.py query
    python3 phase3_temporal/client.py approve
    python3 phase3_temporal/client.py update-approve
"""

from __future__ import annotations

import asyncio
import sys

from temporalio.client import Client

from worker import TASK_QUEUE
from workflows import LearningWorkflow

# 使用稳定的业务级 Workflow ID：
# 如果不小心重复执行两次 `start`，Temporal 默认会阻止同时存在两个同 ID 的运行中任务，
# 天然提供业务级防重保护！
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

    # 无需保留刚才 start 时的内存对象，新进程直接按 Workflow ID 取回句柄即可继续交互。
    handle = client.get_workflow_handle(WORKFLOW_ID)
    if action == "query":
        # 只读：不产生历史事件，不影响执行状态。
        print("Status:", await handle.query(LearningWorkflow.get_status))
    elif action == "approve":
        # Signal：异步发后即返，下面再通过 handle.result() 等待 Workflow 最终产出。
        await handle.signal(LearningWorkflow.approve, True)
        print("Result:", await handle.result())
    elif action == "reject":
        await handle.signal(LearningWorkflow.approve, False)
        print("Result:", await handle.result())
    elif action == "update-approve":
        # Update：同步等待 Workflow 受理并返回校验结果（例如 Accepted / Ignored / Already decided）。
        resp = await handle.execute_update(LearningWorkflow.submit_decision, True)
        print("Update response:", resp)
        print("Result:", await handle.result())
    else:
        raise SystemExit(f"未知操作: {action}")


if __name__ == "__main__":
    asyncio.run(main())
