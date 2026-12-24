"""Day 12：LangGraph Interrupt 人工审批与最常见的副作用重跑陷阱。

【为什么必须专门写“反例 vs 正解”对比？】（对应手册 5.7 & 5.8）
几乎所有初学 LangGraph `interrupt()` 的人都会误以为：
    “Python 会暂停在 `interrupt()` 那一行，审批回来后再接着往下跑（就像协程挂起）。”
**这是错的！** 跨进程/跨小时恢复时根本不存在原来的 Python 调用栈。
LangGraph 真正的恢复机制是：**从被中断节点的【第一行】重新开始执行**，直到再碰到 `interrupt()` 时
把用户传进来的 `Command(resume=...)` 值作为返回值交出来。

后果是什么？
- 反例：如果 `send_email()` 写在 `interrupt()` 前面，那么首次执行发 1 次邮件，恢复时重跑节点又发第 2 次！
- 正解：
  1. `approval` 审批节点保持**纯净**（只调用 `interrupt()`，零外部副作用）；
  2. 把真正产生副作用的逻辑拆到审批通过之后的独立节点 `finish`；
  3. 即使 `finish` 以后因故障/重放被再次执行，也用 `idempotency_key` 保证副作用只生效 1 次！

【版本兼容说明】
本机当前安装的是 `langgraph 0.2.76`：
1. `graph.invoke(...)` 尚无新版手册中的 `durability="sync"` 参数；
2. 中断载荷存放在 `graph.get_state(cfg).tasks[i].interrupts` 中，而非返回字典的 `"__interrupt__"` 字段。
所以下面写了 `_read_interrupts()` 同时兼容新旧版本。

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
    # 新版 LangGraph 会把中断信息直接附在 invoke 返回值里，优先读取；
    if isinstance(result, dict) and result.get("__interrupt__"):
        return list(result["__interrupt__"])
    # 旧版（如本机 0.2.76）需要再查一次当前快照里的挂起任务列表。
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
        # ❌ 错在这里：恢复执行时会重新进入 bad_approval_node 开头，导致这里再跑一次！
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
    # Command(resume=True) 会作为 bad_approval_node 里 interrupt(...) 的返回值注入。
    resumed = graph.invoke(Command(resume=True), cfg)
    print("  恢复结果:", resumed)
    print(f"  ⚠️ 邮件共发送了 {email_sent_count} 次（预期应为 1 次）！")


def build_good_graph(checkpointer):
    # 模拟带唯一键校验的外部通知服务（真实场景请用数据库 UNIQUE 约束或第三方幂等 API）。
    sent_keys: set[str] = set()
    counters = {"generate": 0, "notify_attempt": 0, "notify_effective": 0}

    def generate_plan(state: ApprovalState) -> dict:
        counters["generate"] += 1
        print(f"  [GOOD] generate_plan 运行第 {counters['generate']} 次")
        return {"plan": f"学习 {state['repo']}：架构、源码、故障实验"}

    def request_approval(state: ApprovalState) -> dict:
        # ✅ 审批节点保持绝对纯净：就算恢复时从头重跑 10 次，也完全没有外部副作用。
        decision = interrupt({"question": "是否确认学习计划？", "plan": state["plan"]})
        return {"approved": decision is True}

    def execute_idempotent_action(state: ApprovalState) -> dict:
        if not state.get("approved"):
            return {"result": "学习计划已拒绝"}
        # ✅ 副作用节点单独拆分 + 稳定幂等键兜底：双重保险防重发/重插。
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
    # 注意 next 指向 ('approval',)：因为 approval 节点中途触发了 interrupt 尚未提交完成，
    # 而上游 generate 已经完成并落盘 Checkpoint，所以恢复时不会再跑 generate！
    print("  暂停时状态 next:", graph.get_state(cfg).next)

    final = graph.invoke(Command(resume=True), cfg)
    print("  恢复完成:", final)
    print(f"  执行计数: {counters}（generate 只运行 1 次，副作用仅生效 1 次）")


def run_sqlite_mode(action: str) -> None:
    """跨进程恢复实验入口：安装 langgraph-checkpoint-sqlite 后可用两个不同进程 start -> approve。"""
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
    # 使用 with 上下文管理 SQLite 连接，保证进程退出前连接正确刷新并关闭。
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
