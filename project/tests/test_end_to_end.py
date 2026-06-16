"""
project/tests/test_end_to_end.py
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


import json
import os

from project.main import Orchestrator


def load_eval_dataset():
    path = os.path.join(os.path.dirname(__file__), "eval_dataset.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_orchestrator():
    orch = Orchestrator()
    dataset = load_eval_dataset()
    passed = 0

    for sample in dataset:
        result = orch.handle(sample["input"])
        intent_ok = result["intent"] == sample["expected_intent"]
        keywords_ok = all(kw in result["answer"] for kw in sample["expected_keywords"])

        if intent_ok and keywords_ok:
            passed += 1
            print(f"✅ {sample['input']}")
        else:
            print(f"❌ {sample['input']}")
            print(f"   intent={result['intent']}, answer={result['answer'][:80]}...")

    print(f"\n通过：{passed}/{len(dataset)}")
    return passed == len(dataset)


if __name__ == "__main__":
    test_orchestrator()