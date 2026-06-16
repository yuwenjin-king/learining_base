"""
Day 3 - Function Calling 进阶：多轮调用与异常反馈

学习目标：
- 处理工具执行失败，让模型根据错误信息修正参数。
- 理解多轮 tool 消息在对话历史中的作用。
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.mock_llm import MockLLM


def get_weather(city: str) -> str:
    """模拟天气查询，故意让某些城市失败。"""
    supported = {"北京", "上海", "广州", "深圳", "beijing", "shanghai"}
    if city.lower() not in supported:
        raise ValueError(f"暂不支持查询城市：{city}，请使用北京、上海、广州、深圳。")
    return f"{city} 今天晴，气温 22-28°C。"


def calculate(a: float, b: float, operator: str) -> str:
    if operator == "/" and b == 0:
        raise ZeroDivisionError("除数不能为零。")
    ops = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}
    if operator not in ops:
        raise ValueError(f"不支持的运算符：{operator}")
    return f"{a} {operator} {b} = {ops[operator]}"


TOOLS_MAP = {"get_weather": get_weather, "calculate": calculate}

TOOLS_DEFINITION = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称"}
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
                    "a": {"type": "number"},
                    "b": {"type": "number"},
                    "operator": {"type": "string", "enum": ["+", "-", "*", "/"]},
                },
                "required": ["a", "b", "operator"],
            },
        },
    },
]


def execute_with_retry(client, messages, max_retries=2):
    """
    调用模型并执行工具，遇到工具执行失败时把错误反馈给模型，允许它重试。
    """
    for attempt in range(max_retries + 1):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=TOOLS_DEFINITION,
            tool_choice="auto",
        )
        msg = response.choices[0].message

        if not msg.tool_calls:
            return msg.content

        # 把模型想调用工具的消息加入历史
        messages.append(msg.model_dump())

        for call in msg.tool_calls:
            func_name = call.function.name
            args = json.loads(call.function.arguments)
            print(f"  [尝试 {attempt + 1}] {func_name}({args})")

            try:
                result = TOOLS_MAP[func_name](**args)
                print(f"  结果：{result}")
            except Exception as e:
                result = f"工具执行失败：{e}"
                print(f"  失败：{result}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": func_name,
                    "content": result,
                }
            )

    # 重试用尽后，让模型做最后总结
    final = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=TOOLS_DEFINITION,
    )
    return final.choices[0].message.content


def main():
    client = MockLLM()

    system_prompt = """你是智能助手。如果工具调用失败，请仔细阅读错误信息，
修正参数后再次尝试；如果无法解决，请向用户说明原因。"""

    questions = [
        "杭州天气怎么样？",  # 不支持的城市，应该触发错误并修正为支持的城市
        "100 除以 0 等于多少？",  # 除零错误
    ]

    for question in questions:
        print("\n" + "=" * 50)
        print(f"用户：{question}")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        answer = execute_with_retry(client, messages)
        print(f"助手：{answer}")


if __name__ == "__main__":
    main()
