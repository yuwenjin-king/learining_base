"""
Day 9 - RAG 进阶：分块策略、重排序、引用来源

学习目标：
- 让 RAG 输出标注答案来源段落。
- 理解分块（chunking）和重排序（rerank）对检索质量的影响。
"""

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.mock_llm import MockLLM


LONG_DOCUMENT = """Python 是一种解释型、面向对象、动态数据类型的高级程序设计语言。
它由 Guido van Rossum 于 1991 年发布。
Python 的语法简洁优雅，强调代码的可读性。

列表推导式是 Python 中非常强大的特性。
它可以用一行代码创建列表，例如 numbers = [x * 2 for x in range(10)]。
列表推导式比传统的 for 循环更简洁，也通常更快。

字典推导式与列表推导式类似，但用于创建字典。
例如 squares = {x: x**2 for x in range(5)}。

Agent 是能够感知环境并采取行动以实现目标的智能体。
大模型 Agent 通常使用 Function Calling 或 ReAct 框架与外部工具交互。
"""


def chunk_document(text: str, chunk_size: int = 40, overlap: int = 10) -> list[str]:
    """按字符数分块（生产环境通常按 token 或语义分块）。"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def retrieve(query: str, chunks: list[str], top_k: int = 3) -> list[tuple[int, str]]:
    """关键词匹配 + 返回 chunk 索引。"""
    query_words = set(query.lower())
    scored = []
    for idx, chunk in enumerate(chunks):
        score = len(query_words & set(chunk.lower()))
        scored.append((score, idx, chunk))
    scored.sort(reverse=True, key=lambda x: x[0])
    return [(idx, chunk) for _, idx, chunk in scored[:top_k]]


def rerank_by_keyword_density(
    query: str, candidates: list[tuple[int, str]]
) -> list[tuple[int, str]]:
    """简单的重排序：按查询词在 chunk 中的密度排序。"""
    query_words = set(query.lower())
    scored = []
    for idx, chunk in candidates:
        density = sum(1 for w in chunk.lower() if w in query_words) / max(len(chunk), 1)
        scored.append((density, idx, chunk))
    scored.sort(reverse=True, key=lambda x: x[0])
    return [(idx, chunk) for _, idx, chunk in scored]


def build_prompt(query: str, chunks: list[tuple[int, str]]) -> str:
    context = "\n\n".join(
        f"[来源 {idx + 1}] {chunk}" for idx, chunk in chunks
    )
    return f"""请根据以下参考资料回答问题，并在回答中标注来源编号。
如果资料中没有相关信息，请说明不知道。

参考资料：
{context}

问题：{query}

要求：
1. 先给出答案。
2. 在答案后用“来源：”列出引用的来源编号。
"""


def main():
    client = MockLLM()
    chunks = chunk_document(LONG_DOCUMENT)

    print("=== 文档分块 ===")
    for i, c in enumerate(chunks):
        print(f"[{i + 1}] {c[:50]}...")

    query = "Python 列表推导式有什么优势？"
    candidates = retrieve(query, chunks)
    reranked = rerank_by_keyword_density(query, candidates)

    print("\n=== 检索并重排序后的文档 ===")
    for idx, chunk in reranked:
        print(f"[{idx + 1}] {chunk[:60]}...")

    prompt = build_prompt(query, reranked)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
    )
    print(f"\n回答：\n{response.choices[0].message.content}")


if __name__ == "__main__":
    main()
