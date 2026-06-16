"""
Day 18 - 可观测性：日志、Tracing、成本统计

学习目标：
- 集成一个最小 Tracing 系统，记录每次 LLM 调用。
- 统计 token 使用量（模拟）和工具调用次数。
"""

import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.mock_llm import MockLLM


@dataclass
class TraceSpan:
    name: str
    start: float
    end: float | None = None
    input_data: Any = None
    output_data: Any = None
    metadata: dict = field(default_factory=dict)
    children: list = field(default_factory=list)

    def finish(self, output_data: Any = None):
        self.end = time.time()
        self.output_data = output_data

    def to_dict(self):
        return {
            "name": self.name,
            "duration_ms": round((self.end - self.start) * 1000, 2) if self.end else None,
            "input": self.input_data,
            "output": self.output_data,
            "metadata": self.metadata,
            "children": [c.to_dict() for c in self.children],
        }


class TracedClient:
    """包装 MockLLM，自动记录每次调用。"""

    def __init__(self, client):
        self.client = client
        self.traces: list[TraceSpan] = []

    def chat_completions_create(self, **kwargs):
        span = TraceSpan(name="llm_call", start=time.time(), input_data=kwargs)
        response = self.client.chat.completions.create(**kwargs)
        span.finish(output_data=response.choices[0].message.model_dump())
        span.metadata = {
            "model": kwargs.get("model"),
            "timestamp": datetime.now().isoformat(),
            # 生产环境从 response.usage 读取真实 token 数
            "tokens_used": len(str(kwargs.get("messages"))) // 4,
        }
        self.traces.append(span)
        return response

    def report(self):
        total_calls = len(self.traces)
        total_tokens = sum(t.metadata.get("tokens_used", 0) for t in self.traces)
        total_duration = sum(t.end - t.start for t in self.traces if t.end)
        return {
            "total_calls": total_calls,
            "total_tokens": total_tokens,
            "total_duration_s": round(total_duration, 3),
            "traces": [t.to_dict() for t in self.traces],
        }


def main():
    base_client = MockLLM()
    client = TracedClient(base_client)

    # 模拟两次调用
    for question in ["北京天气怎么样？", "10 加 5 等于多少？"]:
        client.chat_completions_create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": question}],
        )

    report = client.report()
    print("=== 可观测性报告 ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
