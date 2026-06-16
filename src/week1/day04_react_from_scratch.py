"""
Day 4 - ReAct 框架：从零手写“思考-行动-观察”循环

学习目标：
- 不依赖任何高级框架，实现一个最小 ReAct Agent。
- 理解 Thought、Action、Observation 的循环机制。
"""

import json
import os
import re
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.mock_llm import MockLLM


def get_weather(city: str) -> str:
    return f"{city} 今天晴，气温 22-28°C，微风。"


def calculate(a: float, b: float, operator: str) -> str:
    ops = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}
    return f"{a} {operator} {b} = {ops[operator]}"


TOOLS = {"get_weather": get_weather, "calculate": calculate}


def build_react_prompt(question: str) -> str:
    """构造 ReAct 风格的提示词。"""
    tool_descs = "\n".join(
        f"- {name}{func.__code__.co_varnames[:func.__code__.co_argcount]}: {func.__doc__}"
        for name, func in TOOLS.items()
    )

    return f"""你是一个智能助手，可以按以下格式解决问题：

可用工具：
{tool_descs}

规则：
1. 先写 Thought: 你的思考过程。
2. 再写 Action: 工具名(参数 JSON)。
3. 工具执行后会返回结果，系统会自动把结果追加到对话中。
4. 当你获得足够信息，写 Action: finish(最终答案)。

开始！

User: {question}
Thought:"""


def parse_action(text: str) -> tuple[str, Any] | tuple[None, None]:
    """从模型输出中解析 Action。"""
    # 匹配 Action: tool_name({...}) 或 Action: finish(最终答案)
    match = re.search(r"Action:\s*(\w+)\((.*?)\)(?=\n|$)", text, re.DOTALL)
    if not match:
        return None, None

    tool_name = match.group(1)
    args_str = match.group(2)

    if tool_name == "finish":
        return tool_name, args_str.strip()

    try:
        args = json.loads(args_str)
    except json.JSONDecodeError:
        args = {}

    return tool_name, args


def run_react(question: str, max_steps: int = 5) -> str:
    client = MockLLM()
    prompt = build_react_prompt(question)
    history = prompt

    for step in range(max_steps):
        print(f"\n--- Step {step + 1} ---")
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": history}],
        )
        raw = response.choices[0].message.content
        print(raw)

        tool_name, args = parse_action(raw)

        if tool_name == "finish":
            return args if isinstance(args, str) else str(args)

        if tool_name and tool_name in TOOLS:
            observation = TOOLS[tool_name](**args)
            history += f"\n{raw}\nObservation: {observation}"
        elif tool_name:
            history += f"\n{raw}\nObservation: 未知工具：{tool_name}"
        else:
            history += f"\n{raw}\nObservation: 没有识别到 Action，请按格式输出。"

    return "超过最大步数，未能完成。"


def main():
    questions = [
        "北京天气怎么样？",
        "135 乘以 27 等于多少？",
    ]
    for q in questions:
        print("\n" + "=" * 60)
        print(f"问题：{q}")
        answer = run_react(q)
        print(f"\n最终答案：{answer}")


if __name__ == "__main__":
    main()
