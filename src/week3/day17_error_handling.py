"""
Day 17 - 错误处理与重试：超时、工具失败、模型不遵循格式

学习目标：
- 为 Agent 增加统一的错误处理与重试机制。
- 让错误信息可反馈、可观测。
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.mock_llm import MockLLM


class RobustToolExecutor:
    """带重试和超时处理的工具执行器。"""

    def __init__(self, tools_map: dict, max_retries: int = 2):
        self.tools_map = tools_map
        self.max_retries = max_retries

    def execute(self, tool_name: str, arguments: dict) -> dict:
        for attempt in range(self.max_retries + 1):
            try:
                # 模拟超时检查
                time.sleep(0.05)
                result = self.tools_map[tool_name](**arguments)
                return {"success": True, "result": result, "attempts": attempt + 1}
            except Exception as e:
                if attempt == self.max_retries:
                    return {
                        "success": False,
                        "error": str(e),
                        "attempts": attempt + 1,
                    }
                time.sleep(0.1 * (attempt + 1))


def get_weather(city: str) -> str:
    if city == "未知":
        raise ValueError("无法识别的城市")
    return f"{city} 今天晴。"


def calculate(a: float, b: float, operator: str) -> str:
    if operator not in {"+", "-", "*", "/"}:
        raise ValueError("非法运算符")
    ops = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}
    return f"{a} {operator} {b} = {ops[operator]}"


def main():
    executor = RobustToolExecutor(
        {"get_weather": get_weather, "calculate": calculate},
        max_retries=2,
    )

    cases = [
        ("get_weather", {"city": "北京"}),
        ("get_weather", {"city": "未知"}),  # 会失败
        ("calculate", {"a": 10, "b": 2, "operator": "x"}),  # 非法运算符
    ]

    for tool_name, args in cases:
        print(f"\n调用 {tool_name}({args})")
        outcome = executor.execute(tool_name, args)
        print(f"结果：{outcome}")


if __name__ == "__main__":
    main()
