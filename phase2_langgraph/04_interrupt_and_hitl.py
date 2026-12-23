"""Day 12：LangGraph Interrupt 人工审批与最常见的副作用重跑陷阱。

对应手册 5.7 & 5.8：
- 反例：在 `interrupt()` 之前直接调用 `send_email()`，恢复时该节点会从开头重新执行，导致邮件发两次！
- 正解：将“人工审批”与“外部副作用”拆成独立节点，并且写入节点使用幂等键保护；
- 跨进程版本：如果已安装 `langgraph-checkpoint-sqlite`，可直接传 `--sqlite` 使用 `SqliteSaver`。
  注意：本机当前安装的是 langgraph 0.2.76，该版本的 `graph.invoke(...)` 尚无新版手册中的
  `durability="sync"` 参数；升级 LangGraph 后可按手册 5.7 加上。

运行方式：
    python3 phase2_langgraph/04_interrupt_and_hitl.py
    python3 phase2_langgraph/04_interrupt_and_hitl.py --sqlite start
    python3 phase2_langgraph/04_interrupt_and_hitl.py --sqlite approve
"""

from __future__ import annotations

import sys
from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class ApprovalState(TypedDict, total=False):
    repo: str
    plan: str
    approved: bool
    result: str


def _read_interrupts(result: dict, graph, cfg: dict) -> list:
    """兼容 langgraph 0.2.76（interrupt 在 state.tasks 中）与新版（result['__interrupt__']）。"""
    if isinstance(result, dict) and result.get("__interrupt__"):
        return list(result["__interrupt__"])
    snap = graph.get_state(cfg)
    found = []
    for task in getattr(snap, "tasks", ()) or ():
        for intr in getattr(task, "interrupts", ()) or ():
            found.append(intr.value)
    return found


def demo_antipattern() -> None:
    print("=== 反例：interrupt() 前的副作用会在恢复时重复执行 ===")
    email_sent_count = 0

    def bad_approval_node(state: ApprovalState) -> dict:
        nonlocal email_sent_count
        email_sent_count += 1
        print(f"  [BAD] 发送通知邮件！第 {email_sent_count} 次")
        approved = interrupt({"question": "是否批准？", "plan": state["plan"]})
        return {"approved": approved is True}

    builder = StateGraph(ApprovalState)
    builder.add_node("approval", bad_approval_node)
    builder.add_edge(START, "approval")
    builder.add_edge("approval", END)
    graph = builder.compile(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "bad-001"}}

    interrupted = graph.invoke({"repo": "langchain-ai/langgraph", "plan": "14-day plan"}, cfg)
    print("  首次中断:", _read_interrupts(interrupted, graph, cfg))
    resumed = graph.invoke(Command(resume=True), cfg)
    print("  恢复结果:", resumed)
    print(f"  ⚠️ 邮件共发送了 {email_sent_count} 次（预期应为 1 次）！")


def build_good_graph(checkpointer):
    sent_keys: set[str] = set()
    counters = {"generate": 0, "notify_attempt": 0, "notify_effective": 0}

    def generate_plan(state: ApprovalState) -> dict:
        counters["generate"] += 1
        print(f"  [GOOD] generate_plan 运行第 {counters['generate']} 次")
        return {"plan": f"学习 {state['repo']}：架构、源码、故障实验"}

    def request_approval(state: ApprovalState) -> dict:
        # 审批节点保持纯净，不含外部副作用
        decision = interrupt({"question": "是否确认学习计划？", "plan": state["plan"]})
        return {"approved": decision is True}

    def execute_idempotent_action(state: ApprovalState) -> dict:
        if not state.get("approved"):
            return {"result": "学习计划已拒绝"}
        idem_key = f"{state['repo']}:publish_plan"
        counters["notify_attempt"] += 1
        if idem_key not in sent_keys:
            sent_keys.add(idem_key)
            counters["notify_effective"] += 1
        return {"result": f"学习计划已确认并幂等发布 (key={idem_key})"}

    builder = StateGraph(ApprovalState)
    builder.add_node("generate", generate_plan)
    builder.add_node("approval", request_approval)
    builder.add_node("finish", execute_idempotent_action)
    builder.add_edge(START, "generate")
    builder.add_edge("generate", "approval")
    builder.add_edge("approval", "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer), counters


def demo_good_pattern() -> None:
    print("\n=== 正解：拆分纯净审批节点 + 幂等副作用节点 ===")
    graph, counters = build_good_graph(MemorySaver())
    cfg = {"configurable": {"thread_id": "good-001"}}

    first = graph.invoke({"repo": "langchain-ai/langgraph"}, cfg)
    print("  首次中断:", _read_interrupts(first, graph, cfg))
    print("  暂停时状态 next:", graph.get_state(cfg).next)

    final = graph.invoke(Command(resume=True), cfg)
    print("  恢复完成:", final)
    print(f"  执行计数: {counters}（generate 只运行 1 次，副作用仅生效 1 次）")


def run_sqlite_mode(action: str) -> None:
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError:
        print(
            "未安装 langgraph-checkpoint-sqlite，请先运行:\n"
            "  uv pip install langgraph-checkpoint-sqlite\n"
            "或:\n"
            "  pip3 install -U langgraph-checkpoint-sqlite"
        )
        raise SystemExit(1)

    cfg = {"configurable": {"thread_id": "learning-sqlite-001"}}
    with SqliteSaver.from_conn_string("data/langgraph_checkpoints.db") as saver:
        graph, _ = build_good_graph(saver)
        if action == "start":
            out = graph.invoke({"repo": "langchain-ai/langgraph"}, cfg)
        elif action == "approve":
            out = graph.invoke(Command(resume=True), cfg)
        else:
            out = graph.get_state(cfg)
        print(out)


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--sqlite":
        action = sys.argv[2] if len(sys.argv) >= 3 else "status"
        run_sqlite_mode(action)
        return
    demo_antipattern()
    demo_good_pattern()


if __name__ == "__main__":
    main()
