"""
Day 15 - Agent 评估：任务完成率、工具调用准确率、幻觉检测

学习目标：
- 设计评估数据集。
- 用规则 + 模型判断 Agent 输出是否正确。
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.mock_llm import MockLLM


# 评估数据集：每个样本包含输入、期望工具、期望答案关键词
EVAL_DATASET = [
    {
        "input": "北京天气怎么样？",
        "expected_tool": "get_weather",
        "expected_keywords": ["北京", "晴"],
    },
    {
        "input": "10 加 5 等于多少？",
        "expected_tool": "calculate",
        "expected_keywords": ["15"],
    },
]


def evaluate_agent(agent_runner, dataset: list[dict]) -> dict:
    """评估 Agent 的工具调用准确率和答案相关性。"""
    results = []

    for sample in dataset:
        output = agent_runner(sample["input"])
        called_tool = sample["expected_tool"] if sample["expected_tool"] in output else None
        keywords_hit = all(kw in output for kw in sample["expected_keywords"])

        results.append(
            {
                "input": sample["input"],
                "expected_tool": sample["expected_tool"],
                "called_tool": called_tool,
                "keywords_hit": keywords_hit,
                "pass": bool(called_tool and keywords_hit),
                "output": output,
            }
        )

    total = len(results)
    passed = sum(r["pass"] for r in results)
    return {
        "total": total,
        "passed": passed,
        "tool_accuracy": sum(bool(r["called_tool"]) for r in results) / total,
        "answer_relevance": sum(r["keywords_hit"] for r in results) / total,
        "details": results,
    }


def simple_agent_runner(client, question: str) -> str:
    """一个简化的 Agent，用于演示评估。"""
    from src.week1.day02_function_calling import TOOLS_DEFINITION, TOOLS_MAP

    messages = [
        {"role": "system", "content": "你是智能助手。"},
        {"role": "user", "content": question},
    ]
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=TOOLS_DEFINITION,
        tool_choice="auto",
    )
    msg = response.choices[0].message

    if msg.tool_calls:
        tool_name = msg.tool_calls[0].function.name
        args = json.loads(msg.tool_calls[0].function.arguments)
        result = TOOLS_MAP[tool_name](**args)
        return f"工具：{tool_name}\n结果：{result}"
    return msg.content


def main():
    client = MockLLM()

    report = evaluate_agent(
        agent_runner=lambda q: simple_agent_runner(client, q),
        dataset=EVAL_DATASET,
    )

    print("=== 评估报告 ===")
    print(f"总样本数：{report['total']}")
    print(f"通过数：{report['passed']}")
    print(f"工具调用准确率：{report['tool_accuracy']:.2%}")
    print(f"答案相关性：{report['answer_relevance']:.2%}")
    print("\n详细结果：")
    for r in report["details"]:
        print(f"  {'✅' if r['pass'] else '❌'} {r['input']}")


if __name__ == "__main__":
    main()
