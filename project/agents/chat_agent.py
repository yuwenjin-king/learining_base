"""
project/agents/chat_agent.py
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


class ChatAgent:
    def __init__(self, client):
        self.client = client

    def answer(self, user_input: str, history: list = None) -> str:
        messages = [{"role": "system", "content": "你是一个友好的聊天助手。"}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_input})

        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
        )
        return response.choices[0].message.content