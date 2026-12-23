"""Day 11：Checkpoint、Thread、Run、状态历史与 Time-Travel 重放。

对应手册 5.3 & 5.4：
- 使用 `MemorySaver`（内存级，仅同进程有效）观察 Checkpoint 链表；
- 查看 `get_state(config)` 与 `get_state_history(config)`；
- 演示从历史快照 `graph.invoke(None, snapshot.config)` 重放其后节点，
  并观察副作用计数（重放不会撤销外部世界已发生的动作！）；
- 注：跨进程持久化需要 `langgraph-checkpoint-sqlite` 或 `langgraph-checkpoint-postgres`。

运行方式：
    python3 phase2_langgraph/03_checkpoint_and_history.py
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph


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
    builder.add_node("analyze_node", analyze)
    builder.add_node("plan_node", plan)
    builder.add_node("save_node", save)
    builder.add_edge(START, "analyze_node")
    builder.add_edge("analyze_node", "plan_node")
    builder.add_edge("plan_node", "save_node")
    builder.add_edge("save_node", END)
    return builder.compile(checkpointer=checkpointer)


def main() -> None:
    saver = MemorySaver()
    graph = build_graph(saver)
    config = {"configurable": {"thread_id": "github-learning-001"}}

    print("=== 1. 首次完整执行 ===")
    final = graph.invoke({"repo": "langchain-ai/langgraph"}, config)
    print("  result:", final)
    print("  call counts:", dict(CALL_COUNTS))

    print("\n=== 2. 查看状态历史 (get_state_history，新到旧) ===")
    history = list(graph.get_state_history(config))
    for snap in history:
        cp_id = snap.config["configurable"]["checkpoint_id"]
        print(f"  cp={cp_id} next={snap.next} values={snap.values}")

    # 找到 next == ('plan_node',) 的历史快照，从那里时间旅行重放
    target_snap = next(s for s in history if s.next == ("plan_node",))
    print(f"\n=== 3. 从历史快照重放 (next={target_snap.next}) ===")
    replayed = graph.invoke(None, target_snap.config)
    print("  replayed result:", replayed)
    print("  call counts (注意 analyze 未重跑，但 plan 和 save 重新执行了！):", dict(CALL_COUNTS))

    print("\n=== 4. 对比：用新输入再次 invoke 同一个 thread_id ===")
    rerun = graph.invoke({"repo": "temporalio/temporal"}, config)
    print("  rerun result:", rerun)
    print("  current latest state:", graph.get_state(config).values)


if __name__ == "__main__":
    main()
