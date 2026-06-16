"""
Day 8 - RAG 基础：向量检索 + 提示词增强

学习目标：
- 理解 RAG 的核心流程：加载文档 → 分块 → 向量化 → 检索 → 生成。
- 用本地“伪向量数据库”实现一个最小 RAG。

说明：为了不引入外部依赖，这里用简单的 TF-IDF / 关键词匹配模拟向量检索。
生产环境可替换为：
    - 向量化：OpenAI text-embedding-3-small / sentence-transformers
    - 向量库：Chroma / FAISS / Pinecone
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.mock_llm import MockLLM


DOCUMENTS = [
    "Python 是一种解释型、面向对象、动态数据类型的高级程序设计语言。",
    "Python 的列表推导式可以简洁地创建列表，例如 [x*2 for x in range(10)]。",
    "Agent 是能够感知环境并采取行动以实现目标的智能体。",
    "ReAct 框架让大模型通过“思考-行动-观察”循环解决复杂问题。",
    "Function Calling 允许大模型请求调用外部函数并生成参数。",
]


def simple_retrieve(query: str, docs: list[str], top_k: int = 2) -> list[str]:
    """用关键词重叠度模拟向量检索。"""
    query_words = set(query.lower())
    scored = []
    for doc in docs:
        doc_words = set(doc.lower())
        overlap = len(query_words & doc_words)
        scored.append((overlap, doc))
    scored.sort(reverse=True, key=lambda x: x[0])
    return [doc for _, doc in scored[:top_k]]


def build_rag_prompt(query: str, retrieved_docs: list[str]) -> str:
    context = "\n\n".join(f"- {doc}" for doc in retrieved_docs)
    return f"""请根据以下参考资料回答问题。如果资料中没有相关信息，请说明不知道。

参考资料：
{context}

问题：{query}
"""


def main():
    client = MockLLM()

    queries = [
        "Python 的列表推导式是什么？",
        "什么是 ReAct？",
        "如何提高模型推理速度？",  # 文档中可能没直接答案
    ]

    for query in queries:
        print("\n" + "=" * 50)
        print(f"问题：{query}")
        docs = simple_retrieve(query, DOCUMENTS)
        print("检索到的文档：")
        for d in docs:
            print(f"  - {d}")

        prompt = build_rag_prompt(query, docs)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
        )
        print(f"回答：{response.choices[0].message.content}")


if __name__ == "__main__":
    main()
