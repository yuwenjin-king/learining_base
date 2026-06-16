"""
Day 13 - 工具生态：Web 搜索、代码执行、数据库查询

学习目标：
- 给 Agent 增加搜索和 Python 代码执行工具。
- 理解工具安全边界：代码执行必须隔离/沙箱化。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.mock_llm import MockLLM


# ---------- 工具实现 ----------
def search_web(query: str) -> str:
    """模拟 Web 搜索。生产环境可替换为 DuckDuckGo / SerpAPI / Bing API。"""
    return f"搜索 '{query}' 的结果：\n1. 相关网页摘要 A\n2. 相关网页摘要 B"


def execute_python(code: str) -> str:
    """
    在受限环境中执行 Python 代码。
    ⚠️ 警告：真实场景中绝对不要直接执行用户输入的代码！
    应使用 Docker、RestrictedPython 或专门沙箱。
    """
    allowed_names = {"__builtins__": {}}
    try:
        result = eval(code, allowed_names)
        return f"执行结果：{result}"
    except Exception as e:
        return f"执行失败：{e}"


def query_database(sql: str) -> str:
    """模拟数据库查询。生产环境请使用参数化查询防止 SQL 注入。"""
    return f"执行 SQL：{sql}\n返回 3 行数据。"


TOOLS_MAP = {
    "search_web": search_web,
    "execute_python": execute_python,
    "query_database": query_database,
}

TOOLS_DEFINITION = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "当需要最新信息或外部知识时，进行网络搜索",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute_python",
            "description": "执行 Python 代码进行计算或数据处理（仅用于可信代码）",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_database",
            "description": "查询数据库",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        },
    },
]


def run_tool_agent(client, question: str, max_steps: int = 5) -> str:
    messages = [
        {
            "role": "system",
            "content": "你是智能助手，可以使用搜索、Python 执行和数据库查询工具。",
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
            func_name = call.function.name
            args = json.loads(call.function.arguments)
            print(f"  [工具] {func_name}({args})")
            result = TOOLS_MAP[func_name](**args)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": func_name,
                    "content": result,
                }
            )

    return "超过最大步数。"


def main():
    client = MockLLM()
    questions = [
        "搜索一下最近的 AI 新闻。",
        "用 Python 计算 2 的 10 次方。",
    ]
    for q in questions:
        print("\n" + "=" * 50)
        print(f"用户：{q}")
        print(f"助手：{run_tool_agent(client, q)}")


if __name__ == "__main__":
    main()
