"""
Day 19 - 工作流编排：固定流程 vs 动态 Agent

学习目标：
- 用状态机实现一个可配置的工作流引擎。
- 理解“固定工作流”和“动态 Agent 决策”各自的适用场景。
"""

from typing import Callable


class WorkflowEngine:
    """最小状态机工作流引擎。"""

    def __init__(self):
        self.steps: list[dict] = []

    def add_step(self, name: str, action: Callable, condition: Callable | None = None):
        self.steps.append({"name": name, "action": action, "condition": condition})
        return self

    def run(self, context: dict) -> dict:
        for step in self.steps:
            print(f"\n[执行步骤] {step['name']}")

            if step["condition"] and not step["condition"](context):
                print("  条件不满足，跳过")
                continue

            result = step["action"](context)
            context[step["name"]] = result
            print(f"  结果：{result}")

        return context


def classify_intent(ctx: dict) -> str:
    q = ctx["query"].lower()
    if "天气" in q:
        return "weather"
    if any(op in q for op in ["+", "-", "*", "/", "加", "减"]):
        return "math"
    return "chat"


def handle_weather(ctx: dict) -> str:
    return "北京今天晴。"


def handle_math(ctx: dict) -> str:
    return "10 + 5 = 15"


def handle_chat(ctx: dict) -> str:
    return "你好，有什么可以帮你的？"


def final_answer(ctx: dict) -> str:
    intent = ctx.get("intent")
    branch_map = {
        "weather": "weather_branch",
        "math": "math_branch",
        "chat": "chat_branch",
    }
    key = branch_map.get(intent, "branch_result")
    return f"综合结果：{ctx.get(key, '无')}"


def main():
    engine = WorkflowEngine()

    # 固定流程：分类 -> 分支处理 -> 汇总输出
    engine.add_step("intent", classify_intent)
    engine.add_step(
        "weather_branch",
        handle_weather,
        condition=lambda ctx: ctx.get("intent") == "weather",
    )
    engine.add_step(
        "math_branch",
        handle_math,
        condition=lambda ctx: ctx.get("intent") == "math",
    )
    engine.add_step(
        "chat_branch",
        handle_chat,
        condition=lambda ctx: ctx.get("intent") == "chat",
    )
    engine.add_step("final", final_answer)

    for query in ["北京天气怎么样？", "10 加 5", "你好"]:
        print("\n" + "=" * 50)
        print(f"输入：{query}")
        result = engine.run({"query": query})
        print(f"最终输出：{result['final']}")


if __name__ == "__main__":
    main()
