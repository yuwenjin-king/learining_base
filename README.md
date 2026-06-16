# learining_base - Agent 学习仓库

本仓库用于系统学习 LLM Agent 开发，包含一个 4 周学习路线图和对应每一天的可运行代码示例。

## 仓库结构

```
learining_base/
├── plan/
│   └── leanring_plan.md       # 4 周学习路线图
├── code/
│   ├── mock_llm.py            # Mock LLM 客户端，所有示例可离线运行
│   ├── week1/                 # 第一周代码：Function Calling → ReAct → 记忆
│   ├── week2/                 # 第二周代码：RAG、多 Agent、工具生态
│   ├── week3/                 # 第三周代码：评估、安全、可观测性、工作流
│   └── week4/                 # 第四周代码：综合项目脚手架
├── project/                   # 第四周综合项目：个人知识管家 Agent
├── notes/                     # 每周复盘模板
└── README.md                  # 本文件
```

## 快速开始

所有代码使用 Python 标准库实现，无需 API Key 即可运行：

```bash
# 第一周示例
python src/week1/day02_function_calling.py
python src/week1/day04_react_from_scratch.py

# 第二周示例
python src/week2/day08_rag_basics.py
python src/week2/day11_multi_agent.py

# 第三周示例
python src/week3/day15_evaluation.py
python src/week3/day18_observability.py

# 第四周综合项目
python project/main.py
python project/tests/test_end_to_end.py
```

## 接入真实 LLM

`src/mock_llm.py` 是一个 Mock 客户端。要学习真实模型行为，请把各文件中的：

```python
client = MockLLM()
```

替换为：

```python
from openai import OpenAI
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
```

## 学习建议

1. 先读完 `plan/leanring_plan.md`，了解整体路线。
2. 每天按顺序运行对应代码，边跑边改。
3. 每周末用 `notes/weekX_review.md` 复盘。
4. 第四周以 `project/` 为基础，做自己的 Agent 项目。

## 依赖

大部分示例仅需 Python 3.10+。需要真实 LLM 时安装：

```bash
pip install openai
```

使用 LangChain 的示例已注释，需要时安装：

```bash
pip install langchain langchain-openai
```
