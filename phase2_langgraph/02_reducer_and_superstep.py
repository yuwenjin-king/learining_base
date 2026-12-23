"""Day 10：Reducer、Pregel Superstep、静态并行与 Send 动态 Fan-Out。

对应手册 4.3 & 4.4：
- 普通字段在并行节点同时写入时会触发 InvalidUpdateError 并发冲突；
- 使用 `Annotated[list[str], operator.add]` 等 Reducer 可以安全合并并行输出；
- 使用 `Send` 可以根据运行时识别出的模块列表动态 fan-out。

运行方式：
    python3 phase2_langgraph/02_reducer_and_superstep.py
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send


class ParallelState(TypedDict, total=False):
    repo: str
    modules: list[str]
    module_notes: Annotated[list[str], operator.add]
    logs: Annotated[list[str], operator.add]
    final_summary: str


def split_repo(state: ParallelState) -> dict:
    return {
        "modules": ["graph_api", "pregel_runtime", "checkpointer"],
        "logs": [f"[Superstep 1] 扫描仓库 {state['repo']}，拆出 3 个模块"],
    }


def analyze_code(state: ParallelState) -> dict:
    return {"logs": ["[Superstep 2 - 并行] 代码结构分析完成"]}


def analyze_deps(state: ParallelState) -> dict:
    return {"logs": ["[Superstep 2 - 并行] 依赖关系分析完成"]}


def analyze_docs(state: ParallelState) -> dict:
    return {"logs": ["[Superstep 2 - 并行] 文档分析完成"]}


def fan_out_modules(state: ParallelState) -> list[Send]:
    """动态分发：为每个模块创建一个 analyze_single_module 任务。"""
    return [Send("analyze_single_module", {"module": m}) for m in state["modules"]]


def analyze_single_module(payload: dict) -> dict:
    module_name = payload["module"]
    return {
        "module_notes": [f"{module_name}: 已提取核心抽象"],
        "logs": [f"[Send Fan-Out] 完成模块分析: {module_name}"],
    }


def aggregate(state: ParallelState) -> dict:
    summary = f"共合并 {len(state.get('module_notes', []))} 份模块笔记：{', '.join(state.get('module_notes', []))}"
    return {
        "final_summary": summary,
        "logs": [f"[Aggregate] {summary}"],
    }


def build_parallel_graph():
    builder = StateGraph(ParallelState)
    builder.add_node("split_repo", split_repo)
    builder.add_node("analyze_code", analyze_code)
    builder.add_node("analyze_deps", analyze_deps)
    builder.add_node("analyze_docs", analyze_docs)
    builder.add_node("analyze_single_module", analyze_single_module)
    builder.add_node("aggregate", aggregate)

    # 静态并行 fan-out：Superstep 2 同时运行 3 个分析节点
    builder.add_edge(START, "split_repo")
    builder.add_edge("split_repo", "analyze_code")
    builder.add_edge("split_repo", "analyze_deps")
    builder.add_edge("split_repo", "analyze_docs")

    # 动态并行 fan-out：Send 派发模块任务（使用 conditional_edges 挂载）
    builder.add_conditional_edges("split_repo", fan_out_modules, ["analyze_single_module"])

    # 等待所有并行分支在同一个 Superstep 完成后汇合
    builder.add_edge(["analyze_code", "analyze_deps", "analyze_docs", "analyze_single_module"], "aggregate")
    builder.add_edge("aggregate", END)
    return builder.compile()


def main() -> None:
    graph = build_parallel_graph()
    print("=== 流式观察每个 Superstep 的输出 (stream_mode='updates') ===")
    for step_idx, chunk in enumerate(graph.stream({"repo": "langchain-ai/langgraph"}, stream_mode="updates"), start=1):
        print(f"  Chunk {step_idx}: {list(chunk.keys())}")

    print("\n=== 最终合并状态 ===")
    result = graph.invoke({"repo": "langchain-ai/langgraph"})
    print("  final_summary:", result["final_summary"])
    print("  logs:")
    for line in result["logs"]:
        print("   ", line)


if __name__ == "__main__":
    main()
