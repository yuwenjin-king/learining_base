"""Day 13–14：综合实战 —— GitHub Learning Agent。

【这个文件是如何把 Phase 1 和 Phase 2 串起来的？】
前面 4 个 LangGraph 文件都是“单个特性的放大镜”，这里把它们组合成一条完整的业务闭环：
1. **静态并行 + Reducer**（02）：`analyze_architecture` 与 `analyze_tests` 并行提取知识，
   通过 `Annotated[list[str], operator.add]` 安全汇合到 `findings` 和 `logs`；
2. **反思评估循环 + 预算保护**（01）：`generate_plan -> evaluate_plan`，
   得分不足且未超 `max_iterations` 就回流修订，超预算直接进 `budget_stop` 安全退出；
3. **纯净人工审批中断**（04）：`request_approval` 只调用 `interrupt()`，把副作用彻底隔离出去；
4. **复用 Phase 1 的幂等仓储**（`IdempotentLearningRepository`）：
   批准后进入 `save_plan`，以 `{task_id}:save_learning_plan` 幂等落库并同事务写 Outbox，
   体现生产系统中 **“LangGraph 管内层 AI 编排，数据库/UNIQUE 约束管业务最终一致性”** 的分层原则！

【扩展练习建议】
目前拒绝后会进入 `rejected` 终止；你可以试着把 `route_approval` 改造成带 `feedback`
跳回 `generate_plan`（记得同时检查 `max_iterations` 防无限退回！）。

运行方式：
    python3 phase2_langgraph/05_github_learning_agent.py
"""

from __future__ import annotations

import operator
import sys
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

# 为什么要把项目根目录插入 sys.path？
# 这样无论你是用 `python3 phase2_langgraph/05_github_learning_agent.py` 直接当脚本跑，
# 还是从其他目录导入，都能正常找到同级的 `phase1_runtime` 包，不会报 ModuleNotFoundError。
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from phase1_runtime.idempotency import IdempotentLearningRepository


class GitHubLearningState(TypedDict, total=False):
    task_id: str
    repo_url: str
    # 并行节点共同写入的列表，必须配 Reducer，避免并发覆盖冲突。
    findings: Annotated[list[str], operator.add]
    logs: Annotated[list[str], operator.add]
    learning_plan: str
    score: int
    iterations: int
    max_iterations: int
    approved: bool
    feedback: str
    final_result: str
    record_id: int
    deduplicated: bool


def build_agent(db_path: str | Path, checkpointer=None):
    # 把数据库仓储依赖放在 build_agent 闭包里初始化，方便传入临时 db_path 做测试隔离，
    # 同时返回 `(graph, repo_store)` 让调用方在跑完后能直接核查落库记录数与 Outbox。
    repo_store = IdempotentLearningRepository(db_path)

    def fetch_metadata(state: GitHubLearningState) -> dict:
        return {"logs": [f"[fetch_metadata] 获取仓库元信息: {state['repo_url']}"]}

    def analyze_architecture(state: GitHubLearningState) -> dict:
        return {
            "findings": ["核心分层: Graph API -> Pregel Runtime -> Checkpointer"],
            "logs": ["[parallel] 架构分析完成"],
        }

    def analyze_tests(state: GitHubLearningState) -> dict:
        return {
            "findings": ["重点测试: 状态机转换、故障恢复、幂等去重"],
            "logs": ["[parallel] 测试策略分析完成"],
        }

    def generate_plan(state: GitHubLearningState) -> dict:
        it = state.get("iterations", 0) + 1
        findings_text = "；".join(state.get("findings", []))
        if it == 1 and not state.get("feedback"):
            plan = f"初稿({state['repo_url']}): 阅读文档"
        else:
            extra = f"（融合人工反馈：{state['feedback']}）" if state.get("feedback") else ""
            plan = (
                f"第 {it} 版学习计划({state['repo_url']}): {findings_text} "
                f"+ 动手实现状态机、故障注入与单元测试{extra}"
            )
        return {
            "iterations": it,
            "learning_plan": plan,
            "logs": [f"[generate_plan] iter={it}"],
        }

    def evaluate_plan(state: GitHubLearningState) -> dict:
        plan = state.get("learning_plan", "")
        score = 50 + (20 if "核心分层" in plan else 0) + (20 if "故障注入" in plan else 0)
        return {"score": score, "logs": [f"[evaluate_plan] score={score}"]}

    def route_eval(state: GitHubLearningState) -> Literal["generate_plan", "request_approval", "budget_stop"]:
        # 优先判定是否达标；不达标再判定预算是否耗尽，保证“最后一次修订刚好达标”时不会被误杀。
        if state["score"] >= 85:
            return "request_approval"
        if state["iterations"] >= state["max_iterations"]:
            return "budget_stop"
        return "generate_plan"

    def request_approval(state: GitHubLearningState) -> dict:
        # 保持纯净：只挂起并接收人工结构化决定（approved + feedback），不做任何写库或发通知。
        payload = interrupt(
            {
                "question": "请确认最终学习计划（传 {'approved': True/False, 'feedback': '...'}）",
                "score": state["score"],
                "plan": state["learning_plan"],
            }
        )
        # 兼容调用方传布尔值 True/False 或完整 dict，让交互体验更稳健。
        approved = bool(payload.get("approved")) if isinstance(payload, dict) else bool(payload)
        feedback = payload.get("feedback", "") if isinstance(payload, dict) else ""
        return {
            "approved": approved,
            "feedback": feedback,
            "logs": [f"[request_approval] approved={approved}, feedback={feedback!r}"],
        }

    def route_approval(state: GitHubLearningState) -> Literal["save_plan", "rejected"]:
        return "save_plan" if state.get("approved") else "rejected"

    def save_plan(state: GitHubLearningState) -> dict:
        # 业务副作用放在审批通过之后的独立节点，且使用稳定的 `{task_id}:save_learning_plan` 作为幂等键。
        # 注意：这里不要把大体积分析产物塞进 Checkpoint，只回写轻量的 record_id 与 deduplicated 状态。
        rec = repo_store.save_learning_plan(
            task_id=state["task_id"],
            plan=state["learning_plan"],
            idempotency_key=f"{state['task_id']}:save_learning_plan",
        )
        return {
            "record_id": rec.record_id,
            "deduplicated": rec.deduplicated,
            "final_result": f"已幂等保存学习计划 (record_id={rec.record_id}, deduplicated={rec.deduplicated})",
            "logs": [f"[save_plan] record_id={rec.record_id}, dedup={rec.deduplicated}"],
        }

    def rejected(state: GitHubLearningState) -> dict:
        return {
            "final_result": f"学习计划已拒绝，反馈: {state.get('feedback', '')}",
            "logs": ["[rejected] 任务终止"],
        }

    def budget_stop(state: GitHubLearningState) -> dict:
        return {
            "final_result": "评估未通过且达到最大迭代次数，已终止并等待人工介入",
            "logs": ["[budget_stop] 预算耗尽"],
        }

    builder = StateGraph(GitHubLearningState)
    builder.add_node("fetch_metadata", fetch_metadata)
    builder.add_node("analyze_architecture", analyze_architecture)
    builder.add_node("analyze_tests", analyze_tests)
    builder.add_node("generate_plan", generate_plan)
    builder.add_node("evaluate_plan", evaluate_plan)
    builder.add_node("request_approval", request_approval)
    builder.add_node("save_plan", save_plan)
    builder.add_node("rejected", rejected)
    builder.add_node("budget_stop", budget_stop)

    # 拓扑装配：先拉元信息 -> 并行分析（Fan-out）-> 汇合生成（Fan-in）-> 评估循环 -> 审批 -> 幂等落库。
    builder.add_edge(START, "fetch_metadata")
    builder.add_edge("fetch_metadata", "analyze_architecture")
    builder.add_edge("fetch_metadata", "analyze_tests")
    builder.add_edge(["analyze_architecture", "analyze_tests"], "generate_plan")
    builder.add_edge("generate_plan", "evaluate_plan")
    builder.add_conditional_edges(
        "evaluate_plan",
        route_eval,
        {
            "generate_plan": "generate_plan",
            "request_approval": "request_approval",
            "budget_stop": "budget_stop",
        },
    )
    builder.add_conditional_edges(
        "request_approval",
        route_approval,
        {"save_plan": "save_plan", "rejected": "rejected"},
    )
    builder.add_edge("save_plan", END)
    builder.add_edge("rejected", END)
    builder.add_edge("budget_stop", END)

    # 默认用 MemorySaver 方便零依赖运行；跨进程场景直接注入 SqliteSaver/PostgresSaver 即可。
    saver = checkpointer or MemorySaver()
    return builder.compile(checkpointer=saver), repo_store


def main() -> None:
    db_path = Path("data/github_learning_agent.db")
    if db_path.exists():
        db_path.unlink()

    graph, repo_store = build_agent(db_path)
    # 业务上用稳定的 task_id 对应 thread_id，后续和 Temporal 集成时也靠这个键对齐内外两层状态。
    cfg = {"configurable": {"thread_id": "gh-task-001"}}

    print("=== 1. 启动 Agent：并行分析 -> 评估修订 -> 暂停等待审批 ===")
    paused = graph.invoke(
        {
            "task_id": "gh-task-001",
            "repo_url": "langchain-ai/langgraph",
            "iterations": 0,
            "max_iterations": 3,
            "findings": [],
            "logs": [],
        },
        cfg,
    )
    # 兼容新旧 LangGraph 版本读取 interrupt 载荷。
    interrupts = paused.get("__interrupt__") if isinstance(paused, dict) else None
    if not interrupts:
        snap = graph.get_state(cfg)
        interrupts = [i.value for t in getattr(snap, "tasks", ()) or () for i in getattr(t, "interrupts", ()) or ()]
    print("  中断提示:", interrupts)

    print("\n=== 2. 人工批准并恢复执行 ===")
    done = graph.invoke(Command(resume={"approved": True, "feedback": "保留故障注入实验"}), cfg)
    print("  final_result:", done["final_result"])
    print("  数据库记录数:", repo_store.count_records())
    print("  待发送 Outbox:", repo_store.list_unpublished_outbox())
    print("  执行日志:")
    for line in done["logs"]:
        print("   ", line)


if __name__ == "__main__":
    main()
