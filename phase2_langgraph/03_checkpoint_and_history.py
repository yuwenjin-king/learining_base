"""Day 11：Checkpoint、Thread、Run、状态历史与 Time-Travel 重放。

【这个文件重点帮你厘清 3 个最容易混淆的语义】（对应手册 5.3 & 5.4）
1. **Thread / Run / Checkpoint**：
   - `thread_id`：一条可连续维护状态的会话/任务线；
   - `Run`：针对同一个 `thread_id` 的一次 `graph.invoke(...)` 调用；
   - `Checkpoint`：每个 Superstep 边界落下的快照（含 `values` 与下一步 `next`）。
2. **`invoke(None, config)` vs `invoke(new_input, config)`**：
   - `graph.invoke(None, snapshot.config)`：从**指定历史快照**的 `next` 继续往后跑（Time-Travel / 故障续跑）；
   - `graph.invoke({"repo": "..."}, config)`：在同一个 `thread_id` 上提交一份**新输入**开启新 Run！
3. **重放的副作用陷阱（非常重要！）**：
   实验第 3 步从 `next=('plan_node',)` 重放时，`analyze_node` 不会重跑（复用快照结果），
   但 `plan_node` 和 `save_node` 会**重新执行一遍**！
   如果 `save_node` 写了真实数据库且没做幂等保护，就会多出一份重复记录！

【为什么节点名特意叫 `analyze_node / plan_node / save_node`？】
因为 LangGraph 禁止节点名与 `State` TypedDict 中的字段名重名！
之前如果把节点叫 `"plan"`，而 State 里也有 `"plan"` 字段，编译/建图时会直接抛出
`ValueError: 'plan' is already being used as a state key`。

【关于 MemorySaver】
`MemorySaver` 仅用于本进程实验（进程退出即丢失），生产或跨进程恢复需换成 `SqliteSaver` / `PostgresSaver`。

运行方式：
    python3 phase2_langgraph/03_checkpoint_and_history.py
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph


# 用全局计数器模拟“外部副作用调用次数”（例如真实的 LLM 计费次数或数据库 INSERT 次数），
# 让你直观看到 Time-Travel 重放时到底哪些节点被跳过了、哪些节点被重新执行了。
CALL_COUNTS = {"analyze": 0, "plan": 0, "save": 0}


class State(TypedDict, total=False):
    repo: str
    summary: str
    plan: str
    saved_note: str


def analyze(state: State) -> dict:
    CALL_COUNTS["analyze"] += 1
    return {"summary": f"summary({state['repo']})#{CALL_COUNTS['analyze']}"}


def plan(state: State) -> dict:
    CALL_COUNTS["plan"] += 1
    return {"plan": f"plan_from[{state['summary']}]#{CALL_COUNTS['plan']}"}


def save(state: State) -> dict:
    CALL_COUNTS["save"] += 1
    return {"saved_note": f"saved[{state['plan']}]#{CALL_COUNTS['save']}"}


def build_graph(checkpointer):
    builder = StateGraph(State)
    # 节点名故意加 `_node` 后缀，避开 State 字段名 `plan` 避免 LangGraph 命名冲突校验报错。
    builder.add_node("analyze_node", analyze)
    builder.add_node("plan_node", plan)
    builder.add_node("save_node", save)
    builder.add_edge(START, "analyze_node")
    builder.add_edge("analyze_node", "plan_node")
    builder.add_edge("plan_node", "save_node")
    builder.add_edge("save_node", END)
    # 只有传入 checkpointer，图才会在每个 Superstep 后落快照，并支持 get_state_history 与恢复。
    return builder.compile(checkpointer=checkpointer)


def main() -> None:
    saver = MemorySaver()
    graph = build_graph(saver)
    # `configurable.thread_id` 是 LangGraph 定位某条任务快照链的主键。
    config = {"configurable": {"thread_id": "github-learning-001"}}

    print("=== 1. 首次完整执行 ===")
    final = graph.invoke({"repo": "langchain-ai/langgraph"}, config)
    print("  result:", final)
    print("  call counts:", dict(CALL_COUNTS))

    print("\n=== 2. 查看状态历史 (get_state_history，顺序为新到旧) ===")
    history = list(graph.get_state_history(config))
    for snap in history:
        cp_id = snap.config["configurable"]["checkpoint_id"]
        # 注意观察 `snap.next`：最后一个快照的 next=() 表示已经抵达 END；
        # 其余快照的 next 指向“从该快照恢复后接下来将要执行的节点”。
        print(f"  cp={cp_id} next={snap.next} values={snap.values}")

    # 找到 next == ('plan_node',) 的历史快照，从那里时间旅行重放。
    # 关键细节：这里传的是 `target_snap.config`（里面除了 thread_id 还包含具体 checkpoint_id！），
    # 如果只传最外层的 `config`，LangGraph 只会看最新快照（next=()），什么都不会重跑。
    target_snap = next(s for s in history if s.next == ("plan_node",))
    print(f"\n=== 3. 从历史快照重放 (next={target_snap.next}) ===")
    replayed = graph.invoke(None, target_snap.config)
    print("  replayed result:", replayed)
    print("  call counts (注意 analyze 未重跑，但 plan 和 save 重新执行了！):", dict(CALL_COUNTS))

    print("\n=== 4. 对比：用新输入再次 invoke 同一个 thread_id ===")
    # 传入非 None 的 dict 会开启同一 thread 下的新 Run，重新从 START -> analyze_node 开始推进。
    rerun = graph.invoke({"repo": "temporalio/temporal"}, config)
    print("  rerun result:", rerun)
    print("  current latest state:", graph.get_state(config).values)


if __name__ == "__main__":
    main()
