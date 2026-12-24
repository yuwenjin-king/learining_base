"""Day 8–9：LangGraph 基础 StateGraph、条件路由、循环与预算保护。

【为什么要从“纯 Python while 循环”换成 StateGraph？】
在普通脚本里，推理-评估-修订通常写成 `while score < 80: ...`。
一旦流程变复杂，你会发现循环、分支、日志合并、状态快照和中断恢复全都搅在一坨代码里。
LangGraph 把流程显式建模成：
- **State**：所有节点共享的结构化黑板；
- **Node**：只负责“读取 State -> 返回局部更新 dict”，彼此解耦；
- **Edge / Conditional Edge**：声明静态流转或基于状态的动态路由；
- **确定的程序边界**：LLM/生成节点负责产内容，程序路由函数强制约束 `max_iterations`！

【本例流程图】（对应手册 4.2）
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


# 为什么要用 `TypedDict` 且设置 `total=False`？
# - TypedDict 给 LangGraph 提供了显式的 Schema（知道每个字段叫什么、有没有绑定 Reducer）；
# - `total=False` 表示“允许节点只返回它负责的那几个字段（增量更新）”，
#   而不必在启动时一次性填满 `repo_summary / learning_plan / final_status` 所有字段！
class LearningState(TypedDict, total=False):
    repo_url: str
    repo_summary: str
    knowledge_map: list[str]
    learning_plan: str
    quality_score: int
    iterations: int
    max_iterations: int
    final_status: str
    # 为什么 `logs` 要写成 `Annotated[list[str], operator.add]`，而普通字段不写？
    # - 普通字段（如 learning_plan）：默认采用“覆盖写（Last-Write-Wins）”，每次新版计划替换旧版；
    # - logs 字段：绑定 Reducer 函数 `operator.add`（列表拼接），所以每个节点只需返回
    #   `{"logs": ["本节点完成"]}`，LangGraph 会自动把它追加到历史日志里，而不是覆盖掉前面的日志！
    logs: Annotated[list[str], operator.add]


# 设计原则：每个 Node 只返回“自己修改的字段字典”，不要直接原地修改传入的 `state`。
# 原因：LangGraph 会在 Superstep 结束时统一按字段的 Reducer 合并所有更新，也方便做 Checkpoint diff 与并发隔离。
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
    # 模拟“每一轮修订质量逐步提升”的效果，方便观察循环如何收敛。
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


# 为什么把“评估打分”单独拆成 evaluate_plan 节点，而不是塞进 generate_plan 里？
# 因为在真实 Agent 中，“生成”和“评估”往往使用不同的 Prompt 或模型，
# 拆开后既能单独观察 Checkpoint 里的评分，也方便后续替换评估策略或插人工审核节点。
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


# 【核心设计：路由函数只做纯判定，不做副作用或改状态】
# 返回值标注 `Literal[...]` 既让静态检查更安全，也能帮助 LangGraph 准确画出图拓扑。
# 注意：这里【同时】检查 `quality_score >= 80` 和 `iterations >= max_iterations`——
# 永远不要指望 LLM 自己“懂事地停下来”，必须由确定性代码强制兜底防无限循环！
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

    # 显式使用 START / END 哨兵常量，定义入口与终结出口。
    builder.add_edge(START, "analyze_repo")
    builder.add_edge("analyze_repo", "extract_knowledge")
    builder.add_edge("extract_knowledge", "generate_plan")
    builder.add_edge("generate_plan", "evaluate_plan")
    # 为什么传第三个参数（路径映射字典）？
    # 即使路由返回值与节点名一致，显式声明映射能让图可视化/编译校验清楚知道所有可能跳转目标，
    # 防止以后改名时出现运行期才暴露的悬空跳转。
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
    # compile() 会把声明式的图蓝图编译成可执行的 Pregel 运行时实例。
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
