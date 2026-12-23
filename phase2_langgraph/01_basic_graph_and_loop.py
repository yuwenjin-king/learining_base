"""Day 8–9：LangGraph 基础 StateGraph、条件路由、循环与预算保护。

模拟手册 4.2 的 GitHub Learning Agent Graph：
    START -> analyze_repo -> extract_knowledge -> generate_plan -> evaluate_plan
          -- 不通过且预算允许 --> generate_plan
          -- 通过 --------------> finish -> END
          -- 预算耗尽 ----------> fallback -> END

兼容已安装的 langgraph 0.2.76（无需 LLM API Key）。
运行方式：
    python3 phase2_langgraph/01_basic_graph_and_loop.py
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class LearningState(TypedDict, total=False):
    repo_url: str
    repo_summary: str
    knowledge_map: list[str]
    learning_plan: str
    quality_score: int
    iterations: int
    max_iterations: int
    final_status: str
    logs: Annotated[list[str], operator.add]


def analyze_repo(state: LearningState) -> dict:
    repo = state["repo_url"]
    return {
        "repo_summary": f"{repo}: StateGraph + Pregel + Checkpointer",
        "logs": [f"[analyze_repo] 完成仓库分析: {repo}"],
    }


def extract_knowledge(state: LearningState) -> dict:
    return {
        "knowledge_map": ["State/Reducer", "Conditional Edge", "Superstep", "Checkpoint"],
        "logs": ["[extract_knowledge] 提取 4 个核心知识点"],
    }


def generate_plan(state: LearningState) -> dict:
    iteration = state.get("iterations", 0) + 1
    if iteration == 1:
        plan = "初稿：看一遍 README"
    elif iteration == 2:
        plan = "修订稿：阅读 StateGraph 源码并跑通 Demo"
    else:
        plan = "完整稿：源码阅读 + 状态机/Checkpoint/Interrupt 故障注入实验 + 单元测试"
    return {
        "iterations": iteration,
        "learning_plan": plan,
        "logs": [f"[generate_plan] 第 {iteration} 版计划: {plan}"],
    }


def evaluate_plan(state: LearningState) -> dict:
    plan = state.get("learning_plan", "")
    score = 40
    if "源码" in plan:
        score += 30
    if "故障注入" in plan and "单元测试" in plan:
        score += 25
    return {
        "quality_score": score,
        "logs": [f"[evaluate_plan] 第 {state['iterations']} 次评估得分: {score}"],
    }


def route_after_eval(state: LearningState) -> Literal["generate_plan", "finish", "fallback"]:
    if state["quality_score"] >= 80:
        return "finish"
    if state["iterations"] >= state["max_iterations"]:
        return "fallback"
    return "generate_plan"


def finish(state: LearningState) -> dict:
    return {
        "final_status": "PASSED",
        "logs": ["[finish] 评估通过，输出学习计划"],
    }


def fallback(state: LearningState) -> dict:
    return {
        "final_status": "BUDGET_EXHAUSTED",
        "logs": ["[fallback] 达到最大修订预算，终止循环并建议转人工"],
    }


def build_graph():
    builder = StateGraph(LearningState)
    builder.add_node("analyze_repo", analyze_repo)
    builder.add_node("extract_knowledge", extract_knowledge)
    builder.add_node("generate_plan", generate_plan)
    builder.add_node("evaluate_plan", evaluate_plan)
    builder.add_node("finish", finish)
    builder.add_node("fallback", fallback)

    builder.add_edge(START, "analyze_repo")
    builder.add_edge("analyze_repo", "extract_knowledge")
    builder.add_edge("extract_knowledge", "generate_plan")
    builder.add_edge("generate_plan", "evaluate_plan")
    builder.add_conditional_edges(
        "evaluate_plan",
        route_after_eval,
        {
            "generate_plan": "generate_plan",
            "finish": "finish",
            "fallback": "fallback",
        },
    )
    builder.add_edge("finish", END)
    builder.add_edge("fallback", END)
    return builder.compile()


def main() -> None:
    graph = build_graph()

    print("=== 场景 1：预算充足（max_iterations=4），循环修订后通过 ===")
    res_ok = graph.invoke(
        {"repo_url": "langchain-ai/langgraph", "iterations": 0, "max_iterations": 4, "logs": []}
    )
    print(f"  最终状态: {res_ok['final_status']}, 分数: {res_ok['quality_score']}, 迭代: {res_ok['iterations']}")
    for line in res_ok["logs"]:
        print(" ", line)

    print("\n=== 场景 2：预算耗尽（max_iterations=2），防无限循环安全退出 ===")
    res_cap = graph.invoke(
        {"repo_url": "langchain-ai/langgraph", "iterations": 0, "max_iterations": 2, "logs": []}
    )
    print(f"  最终状态: {res_cap['final_status']}, 分数: {res_cap['quality_score']}, 迭代: {res_cap['iterations']}")
    for line in res_cap["logs"]:
        print(" ", line)


if __name__ == "__main__":
    main()
