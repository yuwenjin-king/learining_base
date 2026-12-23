# Phase 3: Temporal 示例说明

## 立即可运行（零外部依赖）

以下两个模拟器不依赖 Temporal Server 或 `temporalio`，现在就可以直接运行理解核心语义：

```bash
# Event History + Replay + NonDeterminismError 演示（Day 16）
python3 phase3_temporal/replay_simulator.py

# Saga 逆序补偿模式演示（Day 19）
python3 phase3_temporal/saga_example.py
```

## 完整 Temporal 实战（需安装 CLI 与 SDK）

当前环境尚未安装 `temporal` CLI 与 `temporalio`。进入第 15 天前执行：

```bash
# 1. 安装 Temporal CLI（macOS）
brew install temporal

# 2. 安装 Python SDK（推荐在 venv 中使用 uv）
uv pip install temporalio
```

### 故障恢复实验步骤（对应手册 7.6）

1. 终端 1 启动开发服务器：
   ```bash
   temporal server start-dev
   ```
2. 终端 2 启动 Worker：
   ```bash
   cd phase3_temporal && python3 worker.py
   ```
3. 终端 3 提交任务并查询进度：
   ```bash
   cd phase3_temporal
   python3 client.py start langchain-ai/langgraph
   python3 client.py query
   ```
4. 观察 `generate_plan` 第 1 次模拟失败后自动重试（Temporal Web UI：`http://localhost:8233`）。
5. 待状态进入 `WAITING_APPROVAL` 后，`Ctrl+C` 停止 Worker（保持 Temporal Server 运行）。
6. 重新启动 Worker，然后执行：
   ```bash
   python3 client.py approve
   ```
7. 在 Web UI 检查 Event History：确认 `analyze_repo` 和已成功的 `generate_plan` 没有因为 Replay 而再次执行！

## Day 20 与 LangGraph 集成提示

将 LangGraph 包裹为 Temporal Activity 时，注意三点（手册 10.2）：
- 使用稳定 `task_id` 作为 LangGraph `thread_id`，并区分「首次启动 / 错误恢复 / 人工恢复」三种输入；
- 明确人工审批由哪一层负责等待（推荐由 Temporal `wait_condition` 管理长期等待，LangGraph 负责单次分析/反思闭环）；
- 避免外层 Activity 重试时盲目传入初始输入导致重跑已完成步骤。
