"""
Day 10 - Agent + RAG：让 Agent 主动决定是否需要查文档

学习目标：
- 把 RAG 封装成工具。
- 让 ReAct / Function Calling Agent 根据问题决定是否检索文档。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.mock_llm import MockLLM


DOCUMENTS = [
    "Python 的列表推导式可以简洁地创建列表。",
    "ReAct 框架让大模型通过思考-行动-观察循环解决问题。",
    "Function Calling 允许模型调用外部函数。",
]


def rag_retrieve(query: str) -> str:
    """RAG 检索工具：返回与查询最相关的文档。"""
    query_words = set(query.lower())
    best_doc = max(
        DOCUMENTS,
        key=lambda doc: len(query_words & set(doc.lower())),
    )
    return best_doc


def calculate(a: float, b: float, operator: str) -> str:
    ops = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}
    return f"{a} {operator} {b} = {ops[operator]}"


TOOLS_MAP = {"rag_retrieve": rag_retrieve, "calculate": calculate}

TOOLS_DEFINITION = [
    {
        "type": "function",
        "function": {
            "name": "rag_retrieve",
            "description": "当问题涉及 Python、Agent、ReAct、Function Calling 等知识时，检索相关文档。",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "检索关键词"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "进行数学计算",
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


def run_agent(client, question: str, max_steps: int = 5) -> str:
    messages = [
        {
            "role": "system",
            "content": "你是智能助手。你可以检索文档或进行计算来回答问题。",
        },
        {"role": "user", "content": question},
    ]

    for _ in range(max_steps):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=TOOLS_DEFINITION,
            tool_choice="auto",
        )
        msg = response.choices[0].message

        if not msg.tool_calls:
            return msg.content

        messages.append(msg.model_dump())
        for call in msg.tool_calls:
            import json
            func = TOOLS_MAP[call.function.name]
            result = func(**json.loads(call.function.arguments))
            print(f"  [工具] {call.function.name}({call.function.arguments}) -> {result}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.function.name,
                    "content": result,
                }
            )

    return "超过最大步数。"


def main():
    client = MockLLM()
    questions = [
        "什么是 ReAct？",  # 应该触发 rag_retrieve
        "15 乘以 8 是多少？",  # 应该触发 calculate
    ]
    for q in questions:
        print("\n" + "=" * 50)
        print(f"用户：{q}")
        print(f"助手：{run_agent(client, q)}")


if __name__ == "__main__":
    main()
