"""
Day 2 - Function Calling 基础：让模型选择工具并生成参数

学习目标：
- 理解工具定义（JSON Schema）的作用。
- 让模型根据用户问题输出 tool_calls。
- 在 Python 中执行工具函数并把结果返回给模型。
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.mock_llm import MockLLM


# ---------- 工具函数 ----------
def get_weather(city: str) -> str:
    """模拟查询天气。"""
    return f"{city} 今天晴，气温 22-28°C，微风。"


def calculate(a: float, b: float, operator: str) -> str:
    """基础计算器。"""
    if operator == "+":
        result = a + b
    elif operator == "-":
        result = a - b
    elif operator == "*":
        result = a * b
    elif operator == "/":
        result = a / b if b != 0 else float("inf")
    else:
        return "不支持的运算符"
    return f"{a} {operator} {b} = {result}"


# 工具注册表：函数名 -> 函数对象
TOOLS_MAP = {
    "get_weather": get_weather,
    "calculate": calculate,
}


# 工具定义，用于告诉模型每个工具能做什么、需要什么参数
TOOLS_DEFINITION = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，例如 Beijing、上海",
                    }
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "对两个数字进行基础运算",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "第一个数字"},
                    "b": {"type": "number", "description": "第二个数字"},
                    "operator": {
                        "type": "string",
                        "enum": ["+", "-", "*", "/"],
                        "description": "运算符",
                    },
                },
                "required": ["a", "b", "operator"],
            },
        },
    },
]


def execute_tool_calls(tool_calls) -> list[dict]:
    """执行模型请求的工具调用，并构造 tool 消息返回。"""
    tool_messages = []
    for call in tool_calls:
        func_name = call.function.name
        args = json.loads(call.function.arguments)

        print(f"\n[工具调用] {func_name}({args})")

        if func_name in TOOLS_MAP:
            result = TOOLS_MAP[func_name](**args)
        else:
            result = f"错误：未知工具 {func_name}"

        tool_messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "name": func_name,
                "content": result,
            }
        )
    return tool_messages


def main():
    client = MockLLM()

    system_prompt = """你是一个智能助手，可以根据用户问题选择合适的工具。
可用工具：get_weather、calculate。
如果用户的问题不需要工具，请直接回答。"""

    # 尝试几个问题
    questions = [
        "北京今天天气怎么样？",
        "135 乘以 27 等于多少？",
        "你好，请介绍一下你自己。",
    ]

    for question in questions:
        print("\n" + "=" * 50)
        print(f"用户：{question}")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=TOOLS_DEFINITION,
            tool_choice="auto",
        )

        msg = response.choices[0].message

        # 情况 1：模型要求调用工具
        if msg.tool_calls:
            print(f"模型决定调用工具：{[tc.function.name for tc in msg.tool_calls]}")
            tool_messages = execute_tool_calls(msg.tool_calls)

            # 把 assistant 的工具请求和 tool 执行结果都加入对话
            messages.append(msg.model_dump())
            messages.extend(tool_messages)

            # 再次调用模型，让它基于工具结果生成自然语言回答
            final_response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                tools=TOOLS_DEFINITION,
            )
            print(f"助手：{final_response.choices[0].message.content}")
        else:
            # 情况 2：模型直接回答
            print(f"助手：{msg.content}")


if __name__ == "__main__":
    main()
