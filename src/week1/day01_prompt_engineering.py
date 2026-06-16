"""
Day 1 - 提示词工程进阶：System Prompt 结构化设计

学习目标：
- 理解 System Prompt 如何约束模型行为。
- 学会用结构化模板（角色、目标、约束、输出格式）编写 Prompt。
"""

import os
import sys

# 让示例能导入 mock_llm
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.mock_llm import MockLLM


def build_structured_prompt():
    """构建一个结构化的 System Prompt。"""
    return """你是一位严谨的编程助教，专门帮助初学者理解 Python 概念。

【角色】
- 耐心、简洁、使用中文。

【目标】
- 用一句话解释概念。
- 给出一个最小可运行代码示例。
- 指出初学者最容易犯的 1 个错误。

【约束】
- 不使用过于专业的术语，必要时用比喻。
- 代码示例必须完整，可以直接复制运行。

【输出格式】
概念：...
示例代码：```python
...
```
常见错误：...
"""


def main():
    # 生产环境请替换为真实客户端：
    # from openai import OpenAI
    # client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    client = MockLLM()

    system_prompt = build_structured_prompt()
    user_question = "什么是列表推导式？"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_question},
        ],
        temperature=0.3,
    )

    print("=== System Prompt ===")
    print(system_prompt)
    print("\n=== User ===")
    print(user_question)
    print("\n=== Assistant ===")
    print(response.choices[0].message.content)



def openai_llm():
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    system_prompt = build_structured_prompt()
    user_question = "什么是列表推导式？"
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_question},
        ],
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    main()
