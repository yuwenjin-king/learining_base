"""
project/tools/llm_client.py - LLM 客户端封装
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


import os
import sys


from src.mock_llm import MockLLM


def get_client():
    """
    生产环境替换为：
        from openai import OpenAI
        return OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    """
    return MockLLM()