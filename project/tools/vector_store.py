"""
project/tools/vector_store.py - 简易向量存储
"""

import os
import sys

def _add_repo_root():
    here = os.path.dirname(os.path.abspath(__file__))
    while here and not os.path.exists(os.path.join(here, 'src')):
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    if here not in sys.path:
        sys.path.insert(0, here)


_add_repo_root()


DOCUMENTS = [
    "ReAct 框架让大模型通过思考-行动-观察循环解决问题。",
    "Function Calling 允许大模型调用外部函数。",
    "Python 的列表推导式可以简洁地创建列表。",
]


class VectorStore:
    def __init__(self):
        self.documents = DOCUMENTS

    def retrieve(self, query: str, top_k: int = 2) -> list[str]:
        query_words = set(query.lower())
        scored = []
        for doc in self.documents:
            score = len(query_words & set(doc.lower()))
            scored.append((score, doc))
        scored.sort(reverse=True, key=lambda x: x[0])
        return [doc for _, doc in scored[:top_k]]