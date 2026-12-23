"""Day 13–14：综合实战 —— GitHub Learning Agent（并行分析 + 循环评估 + 预算保护 + 人工审批 + 幂等 SQLite 落库）。

整合前 4 个 LangGraph 知识点与 Phase 1 的幂等仓储：
1. 并行提取仓库结构、依赖与文档（Reducer 合并日志）；
2. 生成学习计划 -> 自动评估 -> 不达标且预算允许则修订；
3. 纯净审批节点 `interrupt()` 等待人工确认；
4. 批准后通过 `IdempotentLearningRepository` 幂等保存学习计划（并写入 Outbox）。

运行方式：
    python3 phase2_langgraph/05_github_learning_agent.py
"""

from __future__ import annotations

import operator
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

# 让脚本既可从项目根目录直接运行，也可作为模块导入
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from phase1_runtime.idempotency import IdempotentLearningRepository


class GitHubLearningState(TypedDict, total=False):
    task_id: str
    repo_url: str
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
        if state["score"] >= 85:
            return "request_approval"
        if state["iterations"] >= state["max_iterations"]:
            return "budget_stop"
        return "generate_plan"

    def request_approval(state: GitHubLearningState) -> dict:
        payload = interrupt(
            {
                "question": "请确认最终学习计划（传 {'approved': True/False, 'feedback': '...'}）",
                "score": state["score"],
                "plan": state["learning_plan"],
            }
        )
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

    saver = checkpointer or MemorySaver()
    return builder.compile(checkpointer=saver), repo_store


def main() -> None:
    db_path = Path("data/github_learning_agent.db")
    if db_path.exists():
        db_path.unlink()

    graph, repo_store = build_agent(db_path)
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
