"""
project/agents/rag_agent.py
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


from project.tools.vector_store import VectorStore


class RagAgent:
    def __init__(self, client):
        self.client = client
        self.store = VectorStore()

    def answer(self, user_input: str, history: list = None) -> str:
        docs = self.store.retrieve(user_input, top_k=2)
        context = "\n\n".join(f"[来源 {i + 1}] {doc}" for i, doc in enumerate(docs))

        prompt = f"""请根据以下参考资料回答问题，并标注来源。

参考资料：
{context}

问题：{user_input}
"""
        messages = [{"role": "user", "content": prompt}]
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
        )
        return response.choices[0].message.content