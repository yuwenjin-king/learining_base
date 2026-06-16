"""
project/app.py - 交互入口（CLI 示例）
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


from project.main import Orchestrator


def main():
    orch = Orchestrator()
    history = []

    print("个人知识管家 Agent（输入 exit 退出）")
    while True:
        user_input = input("\n你：").strip()
        if user_input.lower() in {"exit", "quit"}:
            break

        result = orch.handle(user_input, history)
        print(f"\nAgent：{result['answer']}")

        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": result["answer"]})


if __name__ == "__main__":
    main()