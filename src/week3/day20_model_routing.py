"""
Day 20 - 模型选型与成本：根据任务难度路由不同模型

学习目标：
- 实现一个根据任务难度路由不同模型的 Agent。
- 理解强模型 vs 快模型的取舍。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.mock_llm import MockLLM


class ModelRouter:
    """根据查询特征选择模型。"""

    def __init__(self, client):
        self.client = client

    def select_model(self, query: str) -> str:
        """简单规则路由。生产环境可用小模型做分类。"""
        q = query.lower()
        complex_indicators = ["为什么", "分析", "比较", "解释", "策略", "方案"]
        if any(kw in q for kw in complex_indicators) or len(query) > 50:
            return "gpt-4o"  # 强模型
        return "gpt-4o-mini"  # 快模型/便宜模型

    def route_and_call(self, query: str):
        model = self.select_model(query)
        print(f"[路由] 选择模型：{model}")

        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": query}],
        )
        return {
            "model": model,
            "answer": response.choices[0].message.content,
        }


def main():
    client = MockLLM()
    router = ModelRouter(client)

    queries = [
        "北京天气怎么样？",  # 简单 -> mini
        "请比较 ReAct 和 Function Calling 的优缺点，并给出适用场景。",  # 复杂 -> 强模型
    ]

    for q in queries:
        print("\n" + "=" * 50)
        print(f"用户：{q}")
        result = router.route_and_call(q)
        print(f"模型：{result['model']}")
        print(f"回答：{result['answer']}")


if __name__ == "__main__":
    main()
