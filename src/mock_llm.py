"""
Mock LLM client for learning examples.

This module provides a fake OpenAI-compatible client so all examples can run
without an API key. In production, replace `MockLLM()` with a real client such as:

    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

The mock understands a few common patterns used in the learning plan:
- Structured system prompts with tool definitions.
- ReAct-style "Thought: ... Action: ..." prompts.
- Direct question answering.
"""

from __future__ import annotations

import json
import re
from typing import Any


class MockChatCompletion:
    """A minimal fake completion object."""

    def __init__(self, message: dict[str, Any]):
        self.choices = [MockChoice(message)]


class MockChoice:
    def __init__(self, message: dict[str, Any]):
        self.message = MockMessage(message)


class MockFunctionCall:
    def __init__(self, data: dict[str, Any]):
        self.name = data.get("name", "")
        self.arguments = data.get("arguments", "{}")


class MockToolCall:
    def __init__(self, data: dict[str, Any]):
        self.id = data.get("id", "")
        self.type = data.get("type", "function")
        self.function = MockFunctionCall(data.get("function", {}))


class MockMessage:
    def __init__(self, data: dict[str, Any]):
        self._data = data
        self.content = data.get("content")
        self.role = data.get("role", "assistant")
        raw_tool_calls = data.get("tool_calls")
        self.tool_calls = (
            [MockToolCall(tc) for tc in raw_tool_calls] if raw_tool_calls else None
        )
        # Provide function_call for older-style examples too.
        self.function_call = data.get("function_call")

    def model_dump(self) -> dict[str, Any]:
        return self._data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]


class MockCompletions:
    def __init__(self, client: MockLLM):
        self.client = client
        self._last_messages: list[dict[str, Any]] = []

    def create(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> MockChatCompletion:
        self._last_messages = messages

        # Build a simple text view of the conversation.
        full_text = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '') or json.dumps(m.get('tool_calls'))}"
            for m in messages
        )
        last_user = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            "",
        )

        # ---------- Function calling mode ----------
        if tools:
            return self._handle_tool_call(last_user, tools, full_text)

        # ---------- ReAct mode ----------
        if "Thought:" in full_text or "Action:" in full_text:
            return self._handle_react(full_text)

        # ---------- Direct answer mode ----------
        return self._handle_direct_answer(last_user, full_text)

    def _detect_operator(self, text: str) -> str:
        """从文本中检测运算符，支持中英文。"""
        text = text.lower()
        if "除以" in text or "/" in text:
            return "/"
        if "乘以" in text or "*" in text:
            return "*"
        if "减" in text or "-" in text:
            return "-"
        if "加" in text or "+" in text:
            return "+"
        return "+"

    def _handle_tool_call(
        self, last_user: str, tools: list[dict[str, Any]], full_text: str
    ) -> MockChatCompletion:
        text = (last_user or "").lower()

        # If the very last message is a tool result, summarize it in natural
        # language. This mirrors real model behaviour after it receives tool
        # outputs and prevents infinite tool-call loops in the mock.
        if self._last_messages and self._last_messages[-1].get("role") == "tool":
            content = self._last_messages[-1].get("content", "")
            return MockChatCompletion(
                {
                    "role": "assistant",
                    "content": f"根据工具返回的结果：{content}",
                }
            )

        # Determine which tool to call using simple keyword matching.
        chosen = None
        arguments: dict[str, Any] = {}

        for tool in tools:
            func = tool.get("function", {})
            name = func.get("name", "")
            params = func.get("parameters", {}).get("properties", {})

            if name == "get_weather":
                # Known cities whitelist to avoid matching arbitrary Chinese text.
                known_cities = [
                    "北京", "上海", "广州", "深圳", "杭州", "南京", "成都", "武汉",
                    "西安", "重庆", "天津", "苏州", "Beijing", "Shanghai",
                ]
                matched_city = None
                for city in known_cities:
                    if city.lower() in last_user.lower():
                        matched_city = city
                        break

                if matched_city:
                    chosen = name
                    arguments = {"city": matched_city}
                    break

                if "weather" in text or "天气" in text:
                    chosen = name
                    arguments = {"city": "Beijing"}
                    break

            if name == "calculate":
                if any(op in text for op in ["+", "-", "*", "/", "加", "减", "乘", "除以", "计算", "等于"]):
                    nums = re.findall(r"\d+(?:\.\d+)?", text)
                    if len(nums) >= 2:
                        op = self._detect_operator(text)
                        arguments = {"a": float(nums[0]), "b": float(nums[1]), "operator": op}
                        break
                    # Not enough numbers: let execute_python or other tools handle it.

            if name == "search_web":
                if "搜索" in text or "search" in text or "查一下" in text:
                    chosen = name
                    arguments = {"query": last_user}
                    break

            if name == "rag_retrieve":
                if any(kw in text for kw in ["文档", "知识", "rag", "react", "function", "agent", "是什么", "什么是"]):
                    chosen = name
                    arguments = {"query": last_user}
                    break

            if name == "execute_python":
                if any(kw in text for kw in ["python", "代码", "执行", "计算"]):
                    chosen = name
                    arguments = {"code": "2 ** 10"}
                    break

        # If we chose a tool, produce a tool_calls response.
        if chosen:
            tool_call_id = f"call_{chosen}"
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": tool_call_id,
                        "type": "function",
                        "function": {
                            "name": chosen,
                            "arguments": json.dumps(arguments, ensure_ascii=False),
                        },
                    }
                ],
            }
            return MockChatCompletion(message)

        # Otherwise answer directly.
        return MockChatCompletion(
            {
                "role": "assistant",
                "content": "我没有识别到需要调用工具的问题，可以直接回答。",
            }
        )

    def _handle_react(self, full_text: str) -> MockChatCompletion:
        # Count how many *completed* observations already exist
        # (i.e. "Observation:" followed by actual content, not empty placeholders).
        obs_count = len(re.findall(r"Observation:\s*\S", full_text))

        # Look for the most recent user question.
        lines = full_text.splitlines()
        question = ""
        for line in reversed(lines):
            if line.lower().startswith("user:") or line.lower().startswith("human:"):
                question = line.split(":", 1)[1].strip()
                break

        q = question.lower()

        # First turn: think and choose an action.
        if obs_count == 0:
            if "天气" in q or "weather" in q:
                known_cities = [
                    "北京", "上海", "广州", "深圳", "杭州", "南京", "成都", "武汉",
                    "西安", "重庆", "天津", "苏州", "Beijing", "Shanghai",
                ]
                city_name = "北京"
                for city in known_cities:
                    if city.lower() in q:
                        city_name = city
                        break
                return MockChatCompletion(
                    {
                        "role": "assistant",
                        "content": (
                            "Thought: 用户想查询天气，我需要调用 get_weather 工具。\n"
                            f"Action: get_weather({json.dumps({'city': city_name}, ensure_ascii=False)})\n"
                            "Observation: "
                        ),
                    }
                )
            if any(op in q for op in ["+", "-", "*", "/", "加", "减", "乘", "除以", "计算", "等于"]):
                nums = re.findall(r"\d+(?:\.\d+)?", q)
                op = self._detect_operator(q)
                return MockChatCompletion(
                    {
                        "role": "assistant",
                        "content": (
                            "Thought: 用户要求计算，我需要调用 calculate 工具。\n"
                            f"Action: calculate({json.dumps({'a': float(nums[0]), 'b': float(nums[1]), 'operator': op})})\n"
                            "Observation: "
                        ),
                    }
                )

            return MockChatCompletion(
                {
                    "role": "assistant",
                    "content": (
                        "Thought: 这个问题不需要工具，我可以直接回答。\n"
                        "Action: finish(我可以直接回答这个问题。)\n"
                        "Observation: "
                    ),
                }
            )

        # After an observation, finish.
        return MockChatCompletion(
            {
                "role": "assistant",
                "content": (
                    "Thought: 我已经获得工具返回的结果，可以给出最终答案。\n"
                    "Action: finish(根据查询结果，答案是相应的结果。)\n"
                    "Observation: "
                ),
            }
        )

    def _handle_direct_answer(self, last_user: str, full_text: str) -> MockChatCompletion:
        return MockChatCompletion(
            {
                "role": "assistant",
                "content": (
                    f"（模拟回答）我收到了你的问题：{last_user}\n"
                    "在实际环境中，这里会返回模型的真实生成结果。"
                ),
            }
        )


class MockLLM:
    """Drop-in replacement for an OpenAI client in the learning examples."""

    def __init__(self) -> None:
        self.chat = type("chat", (), {"completions": MockCompletions(self)})()
