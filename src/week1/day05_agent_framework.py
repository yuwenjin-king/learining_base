"""
Day 5 - 使用单一 Agent 框架：LangChain 基础 Agent 模块

学习目标：
- 用 LangChain 重写 Day 4 的 ReAct Agent。
- 对比手写实现与框架封装的差异。

前置依赖：
    pip install langchain langchain-openai

说明：由于本环境使用 MockLLM，下面代码同时展示了：
1. 如何用 LangChain 实现（注释部分）。
2. 一个等价的、不依赖外部库的轻量封装（可直接运行）。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.mock_llm import MockLLM


def get_weather(city: str) -> str:
    return f"{city} 今天晴，气温 22-28°C，微风。"


def calculate(a: float, b: float, operator: str) -> str:
    ops = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}
    return f"{a} {operator} {b} = {ops[operator]}"


# ===== 可运行的轻量 Agent 封装（不依赖 LangChain）=====
class SimpleAgent:
    """最小 Agent 封装：工具注册、循环调用、结果总结。"""

    def __init__(self, client, tools: dict, system_prompt: str = ""):
        self.client = client
        self.tools = tools
        self.system_prompt = system_prompt or "你是一个智能助手。"

    def run(self, question: str, max_steps: int = 5) -> str:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": question},
        ]

        for _ in range(max_steps):
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                tools=self._build_tool_definitions(),
                tool_choice="auto",
            )
            msg = response.choices[0].message

            if not msg.tool_calls:
                return msg.content

            messages.append(msg.model_dump())
            for call in msg.tool_calls:
                func = self.tools[call.function.name]
                import json
                result = func(**json.loads(call.function.arguments))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.function.name,
                        "content": result,
                    }
                )

        return "超过最大步数。"

    def _build_tool_definitions(self):
        defs = []
        for name, func in self.tools.items():
            defs.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": func.__doc__ or "",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                arg: {"type": "string"}
                                for arg in func.__code__.co_varnames[: func.__code__.co_argcount]
                            },
                            "required": list(func.__code__.co_varnames[: func.__code__.co_argcount]),
                        },
                    },
                }
            )
        return defs


# ===== LangChain 版示例（需要安装依赖后取消注释使用）=====
"""
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

@tool
def get_weather(city: str) -> str:
    \"\"\"查询指定城市的天气\"\"\"
    return f"{city} 今天晴，气温 22-28°C，微风。"

@tool
def calculate(a: float, b: float, operator: str) -> str:
    \"\"\"对两个数字进行基础运算\"\"\"
    ops = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}
    return f"{a} {operator} {b} = {ops[operator]}"

tools = [get_weather, calculate]

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个 helpful 的助手。"),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
agent = create_openai_tools_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
print(executor.invoke({"input": "北京天气怎么样？"}))
"""


def main():
    client = MockLLM()
    agent = SimpleAgent(
        client=client,
        tools={"get_weather": get_weather, "calculate": calculate},
        system_prompt="你是一个智能助手，可以查询天气和做计算。",
    )

    questions = ["北京天气怎么样？", "135 乘以 27 等于多少？"]
    for q in questions:
        print(f"\n用户：{q}")
        print(f"助手：{agent.run(q)}")


if __name__ == "__main__":
    main()
