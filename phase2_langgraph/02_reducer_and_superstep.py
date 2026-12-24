"""Day 10：Reducer、Pregel Superstep、静态并行与 Send 动态 Fan-Out。

【为什么要理解 Pregel Superstep 模型？】（对应手册 4.3 & 4.4）
LangGraph 不是“深度优先随意调函数”，而是按离散的轮次（**Superstep**）推进：
- **同一轮内**被激活的所有节点可以并行运行；
- **本轮结束时**，运行时统一把所有并行节点返回的增量更新，通过各自字段的 **Reducer** 合并进 State；
- **下一轮**节点才能看到上一轮合并后的最新 State（即“轮次边界 = 状态可见性边界 = Checkpoint 边界”）。

【本文件同时演示两种并行方式】
1. **静态并行**：编译期就知道固定有 `analyze_code / analyze_deps / analyze_docs` 3 个分析节点，
   直接画 3 条 `add_edge("split_repo", ...)` 即可；
2. **动态并行（`Send`）**：编译期根本不知道某个 GitHub 仓库拆出来有几个模块（可能 2 个，也可能 20 个！），
   必须等 `split_repo` 运行完拿到 `state["modules"]`，再通过 `Send("analyze_single_module", {"module": m})`
   在运行期动态派发对应数量的子任务（类似 Map-Reduce 的 Map 阶段）。

【初学者常见坑】
如果把 `logs` 或 `module_notes` 的 `Annotated[list[str], operator.add]` 去掉，
同一轮里多个并行节点同时写同一个普通字段时，LangGraph 会立刻报错 `InvalidUpdateError`！
（因为它拒绝靠“谁后跑完谁覆盖谁”这种不确定的竞态来决定最终状态。）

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
    # 两个都会被并行节点同时追加的字段，都必须显式声明 Reducer（operator.add）！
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


# Send 函数的返回值是 list[Send]：
# 每个 Send 可以给目标节点传一份**独立的局部输入 dict**（而不必污染全局共享 State），
# 这就是为什么 `analyze_single_module` 的参数可以直接叫 `payload` 并读取 `payload["module"]`。
def fan_out_modules(state: ParallelState) -> list[Send]:
    """动态分发：为每个模块创建一个 analyze_single_module 任务。"""
    return [Send("analyze_single_module", {"module": m}) for m in state["modules"]]


def analyze_single_module(payload: dict) -> dict:
    module_name = payload["module"]
    # 返回的是单个元素的列表，最终会通过 `operator.add` 合并到全局 `module_notes`。
    # 注意：不要在业务逻辑里强依赖这些并行结果的先后顺序！
    return {
        "module_notes": [f"{module_name}: 已提取核心抽象"],
        "logs": [f"[Send Fan-Out] 完成模块分析: {module_name}"],
    }


def aggregate(state: ParallelState) -> dict:
    # 到了 Superstep 3，前面所有静态 + 动态并行分支的 Reducer 合并一定已经完成。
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

    # 静态并行 fan-out：split_repo 结束后，这 3 个节点会在同一轮 Superstep 2 中同时被调度。
    builder.add_edge(START, "split_repo")
    builder.add_edge("split_repo", "analyze_code")
    builder.add_edge("split_repo", "analyze_deps")
    builder.add_edge("split_repo", "analyze_docs")

    # 动态并行 fan-out：LangGraph 规定 Send 必须通过 `add_conditional_edges` 挂载，
    # 第三个参数 `["analyze_single_module"]` 告诉图编译器可能的动态目标节点（方便校验与画图）。
    builder.add_conditional_edges("split_repo", fan_out_modules, ["analyze_single_module"])

    # Fan-in 汇合边（传入列表）：语义是“等待所有前置节点都完成后，再激活 aggregate”，
    # 避免 aggregate 提前运行读到不完整的 module_notes。
    builder.add_edge(["analyze_code", "analyze_deps", "analyze_docs", "analyze_single_module"], "aggregate")
    builder.add_edge("aggregate", END)
    return builder.compile()


def main() -> None:
    graph = build_parallel_graph()
    # 为什么用 `stream_mode="updates"` 而不是默认的 `values`？
    # `updates` 只打印“每完成一个节点返回了哪些增量更新”，一眼就能观察到并行调度与 Superstep 执行节奏。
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
