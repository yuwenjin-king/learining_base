"""
Day 6 - Agent 记忆机制：Short-term vs Long-term Memory

学习目标：
- 为 Agent 增加历史对话记录，使其能联系上下文调用工具。
- 理解短期记忆（对话历史）与长期记忆（知识库/摘要）的区别。
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.mock_llm import MockLLM


def get_weather(city: str) -> str:
    return f"{city} 今天晴，气温 22-28°C，微风。"


def calculate(a: float, b: float, operator: str) -> str:
    ops = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}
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
                "properties": {"city": {"type": "string"}},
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


class AgentWithMemory:
    """一个带短期记忆的 Agent。"""

    def __init__(self, client, system_prompt: str = ""):
        self.client = client
        self.system_prompt = system_prompt
        # 短期记忆：当前会话的对话历史
        self.history: list[dict] = []
        # 长期记忆：模拟持久化的用户偏好
        self.long_term_memory: dict[str, str] = {}

    def remember(self, key: str, value: str):
        """写入长期记忆。"""
        self.long_term_memory[key] = value

    def _build_system_prompt(self) -> str:
        facts = "\n".join(f"- {k}: {v}" for k, v in self.long_term_memory.items())
        return (
            self.system_prompt
            + "\n以下是你记住的用户信息：\n"
            + (facts if facts else "（暂无）")
        )

    def chat(self, user_input: str) -> str:
        messages = [{"role": "system", "content": self._build_system_prompt()}]
        messages.extend(self.history)
        messages.append({"role": "user", "content": user_input})

        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=TOOLS_DEFINITION,
            tool_choice="auto",
        )
        msg = response.choices[0].message

        # 把用户输入和模型回复加入历史（短期记忆）
        self.history.append({"role": "user", "content": user_input})

        if msg.tool_calls:
            self.history.append(msg.model_dump())
            for call in msg.tool_calls:
                func = TOOLS_MAP[call.function.name]
                result = func(**json.loads(call.function.arguments))
                self.history.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.function.name,
                        "content": result,
                    }
                )

            # 再次调用，获得自然语言回复
            final_response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages + self.history[-len(msg.tool_calls) * 2 :],
                tools=TOOLS_DEFINITION,
            )
            answer = final_response.choices[0].message.content
            self.history.append({"role": "assistant", "content": answer})
            return answer
        else:
            self.history.append({"role": "assistant", "content": msg.content})
            return msg.content


def main():
    client = MockLLM()
    agent = AgentWithMemory(
        client=client,
        system_prompt="你是智能助手。请根据上下文理解用户意图。",
    )

    # 模拟长期记忆：记住用户住在上海
    agent.remember("用户居住地", "上海")

    conversation = [
        "我住在上海，那边天气如何？",
        "帮我算一下 100 除以 4。",
        "刚才那个结果再加上 10 是多少？",  # 需要联系上文
    ]

    for user_input in conversation:
        print(f"\n用户：{user_input}")
        print(f"助手：{agent.chat(user_input)}")

    print("\n--- 完整对话历史 ---")
    for m in agent.history:
        print(f"{m['role']}: {m.get('content') or m.get('tool_calls')}")


if __name__ == "__main__":
    main()
