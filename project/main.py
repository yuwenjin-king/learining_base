"""
project/main.py - 项目主流程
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


from project.agents.chat_agent import ChatAgent
from project.agents.rag_agent import RagAgent
from project.tools.llm_client import get_client


class Orchestrator:
    """主控：根据意图分发到不同 Agent。"""

    def __init__(self):
        self.client = get_client()
        self.chat_agent = ChatAgent(self.client)
        self.rag_agent = RagAgent(self.client)

    def handle(self, user_input: str, history: list = None) -> dict:
        intent = self._classify_intent(user_input)

        if intent == "knowledge":
            answer = self.rag_agent.answer(user_input, history)
        else:
            answer = self.chat_agent.answer(user_input, history)

        return {"intent": intent, "answer": answer}

    def _classify_intent(self, user_input: str) -> str:
        q = user_input.lower()
        knowledge_keywords = ["笔记", "文档", "知识", "什么是", "怎么", "如何", "什么", "function", "agent", "react"]
        if any(kw in q for kw in knowledge_keywords):
            return "knowledge"
        return "chat"


if __name__ == "__main__":
    orch = Orchestrator()
    print(orch.handle("什么是 ReAct？"))
    print(orch.handle("你好！"))