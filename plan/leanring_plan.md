# Agent 学习路线图（4 周进阶版）

> 目标：从零理解 LLM Agent 的核心机制，最终能独立设计、实现并部署一个可运行的 Agent 项目。
> 学习方式：每天 1 个概念 + 1 段可运行代码，强调“手写原理 → 使用框架 → 工程化”。

---

## 第一周：Agent 核心基石 —— 从 Function Calling 到 ReAct

主题：大模型如何“采取行动”，这是所有复杂 Agent 的基础。

| 天数 | 学习内容 | 实操任务 | 代码文件 |
|------|----------|----------|----------|
| Day 1 | LLM API 基础与提示词工程进阶（System Prompt 结构化设计）。 | 使用 Python 调用大模型 API，编写结构化的指令。 | `src/week1/day01_prompt_engineering.py` |
| Day 2 | Function Calling（函数调用）原理：模型如何解析参数并请求执行外部工具。 | 编写 2-3 个基础 Python 函数（查天气、计算器），让模型成功调用。 | `src/week1/day02_function_calling.py` |
| Day 3 | Function Calling 进阶：多轮工具调用与异常反馈。 | 模拟工具执行失败，让模型根据错误信息重新调整参数并再次调用。 | `src/week1/day03_function_calling_advanced.py` |
| Day 4 | ReAct（Reasoning + Acting）框架解析：理解“思考-行动-观察”循环。 | 不依赖高级框架，纯手写一个简单的 ReAct 循环脚本。 | `src/week1/day04_react_from_scratch.py` |
| Day 5 | 引入单一 Agent 框架（LangChain / LlamaIndex / smolagents 基础 Agent 模块）。 | 使用框架重写 Day 4 的代码，体会封装带来的便利与代价。 | `src/week1/day05_agent_framework.py` |
| Day 6 | Agent 的记忆机制（Short-term vs Long-term Memory）。 | 为 Agent 加上历史对话记录，使其能联系上下文调用工具。 | `src/week1/day06_memory.py` |
| Day 7 | 阶段复盘：总结本周踩过的坑；构思下周复杂问答系统的核心业务逻辑和所需工具。 | 写一份 Week 1 复盘笔记。 | `notes/week1_review.md` |

### 本周关键检查点
- [ ] 能不依赖框架，让 LLM 根据用户问题选择合适的工具并生成参数。
- [ ] 能手写一个 ReAct 循环，并在 3 步内回答一个需要工具的问题。
- [ ] 理解“System Prompt + 工具定义 + 历史消息”这三部分如何共同决定 Agent 行为。

---

## 第二周：复杂问答与多 Agent 协作

主题：把单 Agent 扩展为能解决真实问题的系统。

| 天数 | 学习内容 | 实操任务 | 代码文件 |
|------|----------|----------|----------|
| Day 8 | RAG 基础：向量检索 + 提示词增强。 | 用本地文档构建一个简单 RAG，回答文档内容相关问题。 | `src/week2/day08_rag_basics.py` |
| Day 9 | RAG 进阶：分块策略、重排序、引用来源。 | 让 RAG 输出标注答案来源段落。 | `src/week2/day09_rag_advanced.py` |
| Day 10 | Agent + RAG：让 Agent 能主动决定“是否查文档、查什么”。 | 把 RAG 封装成工具，接入 ReAct Agent。 | `src/week2/day10_agent_with_rag.py` |
| Day 11 | 多 Agent 架构：规划 Agent、执行 Agent、校验 Agent。 | 实现一个“主控 + 两个子 Agent”的最小多 Agent 系统。 | `src/week2/day11_multi_agent.py` |
| Day 12 | Agent 通信协议：消息格式、状态共享、任务委托。 | 为多 Agent 系统定义统一消息协议。 | `src/week2/day12_agent_communication.py` |
| Day 13 | 工具生态：Web 搜索、代码执行、数据库查询。 | 给 Agent 增加搜索和 Python 代码执行工具。 | `src/week2/day13_tools_ecosystem.py` |
| Day 14 | 阶段复盘：对比单 Agent vs 多 Agent 的适用场景。 | 写 Week 2 复盘笔记。 | `notes/week2_review.md` |

### 本周关键检查点
- [ ] 能搭建一个基于本地文档的 RAG 问答 Agent。
- [ ] 能实现至少 3 个 Agent 角色的分工协作。
- [ ] 能解释清楚“什么时候该用多 Agent，什么时候单 Agent 就够了”。

---

## 第三周：评估、可靠性与生产化

主题：让 Agent 从“能跑”变成“可信、可维护”。

| 天数 | 学习内容 | 实操任务 | 代码文件 |
|------|----------|----------|----------|
| Day 15 | Agent 评估指标：任务完成率、工具调用准确率、幻觉检测。 | 设计一个评估数据集，对 Week 2 的 Agent 打分。 | `src/week3/day15_evaluation.py` |
| Day 16 | 提示词对抗与防御：注入、越狱、误调用。 | 给 System Prompt 增加安全约束，测试边界 case。 | `src/week3/day16_safety.py` |
| Day 17 | 错误处理与重试：超时、工具失败、模型不遵循格式。 | 为 Agent 增加统一的错误处理与重试机制。 | `src/week3/day17_error_handling.py` |
| Day 18 | 可观测性：日志、Tracing、成本统计。 | 集成一个最小 Tracing 系统，记录每次调用。 | `src/week3/day18_observability.py` |
| Day 19 | 工作流编排：固定流程 vs 动态 Agent。 | 用状态机实现一个可配置的工作流引擎。 | `src/week3/day19_workflow.py` |
| Day 20 | 模型选型与成本：何时用强模型、何时用快模型。 | 实现一个根据任务难度路由不同模型的 Agent。 | `src/week3/day20_model_routing.py` |
| Day 21 | 阶段复盘：总结 Agent 工程化的最佳实践清单。 | 写 Week 3 复盘笔记。 | `notes/week3_review.md` |

### 本周关键检查点
- [ ] 能为自己的 Agent 写一组自动化评估用例。
- [ ] 能识别至少 3 类常见失败模式并给出处理方案。
- [ ] 理解“观测性优先”——先能 trace，再谈优化。

---

## 第四周：综合项目与部署

主题：把所学整合为一个完整项目。

| 天数 | 学习内容 | 实操任务 | 代码文件 |
|------|----------|----------|----------|
| Day 22 | 项目选题与需求拆解：选一个垂直场景（如“智能投研助手”、“代码审查 Agent”、“个人知识管家”）。 | 输出 PRD 与架构图。 | `project/prd.md` |
| Day 23 | 核心数据流设计：用户输入 → 路由 → 工具/Agent → 输出。 | 画出并编码实现主流程。 | `project/main.py` |
| Day 24 | 工具与 Agent 实现：完成至少 3 个核心工具和 2 个 Agent 角色。 | 编写工具与 Agent 模块。 | `project/agents/`, `project/tools/` |
| Day 25 | 前端/交互：CLI、Web UI 或 API。 | 为项目提供一种交互入口。 | `project/app.py` |
| Day 26 | 集成测试与端到端评估。 | 跑通 10 条以上端到端测试。 | `project/tests/` |
| Day 27 | 部署：Docker、环境变量、文档。 | 写出 Dockerfile 和 README。 | `project/Dockerfile`, `project/README.md` |
| Day 28 | 项目复盘：写总结博客/文档，列出继续深入方向。 | 输出项目总结。 | `project/RETROSPECTIVE.md` |

### 本周关键检查点
- [ ] 有一个能运行的端到端项目，可展示给他人。
- [ ] 项目包含清晰的工具定义、Agent 分工、评估用例和部署说明。
- [ ] 能回答“这个 Agent 解决什么问题、为什么需要 Agent、局限在哪”。

---

## 学习资源推荐

1. **必读**
   - OpenAI Function Calling 官方文档
   - ReAct: Synergizing Reasoning and Acting in Language Models（论文）
2. **选读**
   - LangChain / smolagents 官方示例
   - Building LLM Apps（书籍）
3. **动手平台**
   - 本地：Python + OpenAI/Anthropic SDK
   - 在线：Hugging Face smolagents, Coze, Dify（用于快速验证想法）

---

## 建议的学习节奏

- 每天投入 1.5-2 小时：30 分钟读概念 + 60 分钟写代码 + 10 分钟复盘。
- 不要跳过“手写原理”阶段，框架只是加速，不理解原理容易踩坑。
- 每周末用 30 分钟整理本周笔记，把“我踩过的坑”写下来，比抄教程更有价值。
