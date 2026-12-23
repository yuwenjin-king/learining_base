# Agent Runtime + Workflow Engine 知识自测项目

用三种互补方式检验你是否真正掌握了手册 [Agent_Runtime_Workflow_Engine.md](file:///Users/ywj/demo_code/agent_learning/Agent_Runtime_Workflow_Engine.md) 的核心知识（零外部依赖，历史记录与刷新题库保存在 `data/self_test_history.db`）：

1. **客观题自测 + 大模型动态刷题 + 完整答题记录**：内置 28 题，支持调用任意 OpenAI 兼容大模型按手册内容生成新题（`AI-001`...），并且**每次答题会话和每一道题的作答快照**都完整留档。
2. **工程复盘自评（10 题）**：对应手册 15.2 节复习必答问题，支持写简答笔记、对照要点并自评 `0/1/2`。
3. **动手编程挑战 + 自动评测（4 题）**：在 `self_test/challenges/` 补全关键实现并由评测器打分：
   - `c1_fsm_guard.py`：状态机合法转换与 Retry Guard
   - `c2_cas_claim.py`：SQLite 原子 CAS 领取与 Fencing Token 完成写入
   - `c3_backoff_idempotency.py`：指数退避计算与 `UNIQUE` 幂等保存
   - `c4_replay_determinism.py`：Temporal 确定性 Replay 判定与 `NonDeterminismError`

## 一、接入大模型刷新检测题

支持任何 OpenAI Chat Completions 兼容服务（仅使用 Python 标准库，无需额外安装 SDK）：

```bash
# 示例 A：DeepSeek
export LLM_API_KEY="your-api-key"
export LLM_BASE_URL="https://api.deepseek.com/v1"
export LLM_MODEL="deepseek-chat"

# 示例 B：通义千问 DashScope
export LLM_API_KEY="your-api-key"
export LLM_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
export LLM_MODEL="qwen-plus"

# 示例 C：OpenAI（也可直接用 OPENAI_API_KEY / OPENAI_BASE_URL）
export LLM_API_KEY="your-api-key"
export LLM_MODEL="gpt-4o-mini"

# 示例 D：本地 Ollama（免 Key）
export LLM_BASE_URL="http://localhost:11434/v1"
export LLM_MODEL="qwen2.5:14b"
```

> 请勿把真实 API Key 写进代码或提交到仓库，仅通过环境变量注入。

## 二、启动前端 Web 页面（推荐）

零外部依赖，直接启动本地可视化自测台：

```bash
python3 -m self_test.web_server
# 或通过 CLI 子命令启动：
python3 -m self_test.quiz_cli web --port 8765
```

浏览器访问 `http://127.0.0.1:8765`，包含 6 个视图：
- **掌握度总览**：KPI 卡片、6 大主题进度条、薄弱环节建议、最近一次测验入口；
- **开始测验**：支持常规/错题重练、按主题/题源筛选、逐题实时保存与解析反馈；
- **大模型刷题**：调用兼容 API（或离线模拟）生成新题、预览、批次管理；
- **答题记录**：查看每一次测验会话列表，点击查看每一题的题干快照、你的答案、正确答案与解析；
- **工程复盘**：手册 15.2 的 10 题，写笔记、展开要点、自评 `0/1/2`；
- **编程挑战**：实时评测 4 道编程题并支持展开参考答案。

## 三、命令行常用命令

```bash
# 1. 调用大模型刷新检测题（默认追加到题库；--replace-active 停用旧 AI 题但保留全部历史答题记录）
python3 -m self_test.quiz_cli refresh --topic all --count 6
python3 -m self_test.quiz_cli refresh --topic temporal --count 5 --replace-active
python3 -m self_test.quiz_cli refresh --topic langgraph --count 4 --dry-run   # 仅预览不入库
python3 -m self_test.quiz_cli refresh --mock --count 5                       # 无 Key 离线模拟测试
python3 -m self_test.quiz_cli batches                                        # 查看所有刷新批次

# 2. 刷题（默认混合内置题 + 当前有效 AI 题）
python3 -m self_test.quiz_cli quiz
python3 -m self_test.quiz_cli quiz --source generated       # 只刷刚刷新的 AI 题
python3 -m self_test.quiz_cli quiz --topic langgraph --limit 5 --shuffle

# 3. 查看每次答题记录与逐题明细
python3 -m self_test.quiz_cli history                       # 查看全部测验会话列表
python3 -m self_test.quiz_cli history --session 1           # 查看 #1 次答题的每一题作答、正确答案与解析

# 4. 错题本与复盘自评
python3 -m self_test.quiz_cli wrong                         # 重练错题（含内置题与 AI 生成题）
python3 -m self_test.quiz_cli review                        # 手册 15.2 工程复盘问答题自评（支持记录笔记）

# 5. 编程挑战与掌握度总览
python3 -m self_test.quiz_cli challenges
python3 -m self_test.quiz_cli challenges --show-solution c2
python3 -m self_test.quiz_cli report
```

## 四、掌握标准建议

| 维度 | 达标线 | 说明 |
|---|---|---|
| 客观题测验（含 AI 刷新题） | 6 个主题最近答对率均 ≥ 85%，错题本清零 | 检验概念与易错陷阱 |
| 工程复盘自评 | 10 题中至少 8 题达到 `2`（完全掌握） | 检验架构权衡与口头表达 |
| 动手编程挑战 | 4/4 `PASS`（且尽量不看参考答案） | 检验真实工程实现能力 |
