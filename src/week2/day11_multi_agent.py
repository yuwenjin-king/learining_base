"""
Day 11 - 多 Agent 架构：规划 Agent、执行 Agent、校验 Agent

学习目标：
- 实现一个“主控 + 两个子 Agent”的最小多 Agent 系统。
- 理解角色分工：规划（Planner）、执行（Executor）、校验（Reviewer）。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.mock_llm import MockLLM


def calculate(a: float, b: float, operator: str) -> str:
    ops = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}
    return f"{a} {operator} {b} = {ops[operator]}"


def get_weather(city: str) -> str:
    return f"{city} 今天晴，气温 22-28°C。"


class PlannerAgent:
    """规划 Agent：把复杂问题拆成执行步骤。"""

    def __init__(self, client):
        self.client = client

    def plan(self, task: str) -> list[str]:
        prompt = f"""你是一位规划专家。请把下面的任务拆成 2-4 个简单步骤，每步一行。
任务：{task}
步骤："""
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
        )
        steps = [s.strip("- ") for s in response.choices[0].message.content.splitlines() if s.strip()]
        return steps


class ExecutorAgent:
    """执行 Agent：根据步骤调用工具。"""

    def __init__(self, client):
        self.client = client
        self.tools = {"calculate": calculate, "get_weather": get_weather}

    def execute(self, step: str) -> str:
        # 简化版：根据关键词选择工具
        step_lower = step.lower()
        if "天气" in step_lower:
            return get_weather("北京")
        if any(op in step_lower for op in ["+", "-", "*", "/", "计算", "等于"]):
            return calculate(10, 2, "+")
        return f"已执行：{step}"


class ReviewerAgent:
    """校验 Agent：检查执行结果是否合理。"""

    def __init__(self, client):
        self.client = client

    def review(self, task: str, steps: list[str], results: list[str]) -> str:
        prompt = f"""你是一位严格的评审。请检查以下任务执行过程和结果是否合理。
任务：{task}
步骤：
"""
        for s, r in zip(steps, results):
            prompt += f"- {s} -> {r}\n"
        prompt += "\n请给出“通过”或“不通过”，并说明理由。"

        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content


def main():
    client = MockLLM()

    planner = PlannerAgent(client)
    executor = ExecutorAgent(client)
    reviewer = ReviewerAgent(client)

    task = "帮我查询北京天气，并计算 10 加 2 的结果。"
    print(f"任务：{task}\n")

    steps = planner.plan(task)
    print("规划结果：")
    for i, step in enumerate(steps, 1):
        print(f"  {i}. {step}")

    results = [executor.execute(step) for step in steps]
    print("\n执行结果：")
    for step, result in zip(steps, results):
        print(f"  {step} -> {result}")

    review = reviewer.review(task, steps, results)
    print(f"\n评审意见：\n{review}")


if __name__ == "__main__":
    main()
