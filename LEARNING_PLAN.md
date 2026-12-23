# Agent Runtime + Workflow Engine 学习规划（基于 `Agent_Runtime_Workflow_Engine.md`）

> **目标**：先亲手实现可恢复执行引擎的底层原语（状态机、CAS 任务队列、重试退避、Checkpoint、幂等），再过渡到 **LangGraph** 与 **Temporal**，最终独立设计并验收生产级 GitHub 学习 Agent Runtime。  
> **参考手册**：[Agent_Runtime_Workflow_Engine.md](file:///Users/ywj/demo_code/agent_learning/Agent_Runtime_Workflow_Engine.md)  
> **建议节奏**：21 天，每天 2–3 小时（以读源码 + 改代码 + 做故障注入实验为主）

---

## 一、本机环境现状与差异提醒

| 组件 | 当前状态 | 说明 |
|---|---|---|
| Python | `3.10.3` | 满足所有示例要求 |
| `uv` | 已安装（`/Users/ywj/.local/bin/uv`） | 后续可快速建虚拟环境/装包 |
| `pytest` | `9.0.3` | 可直接跑 `tests/` 全套验收测试 |
| `langgraph` | `0.2.76` | **已安装**，Phase 2 示例已按此版本兼容编写 |
| `langgraph-checkpoint-sqlite` | 未安装 | Phase 2 跨进程 SQLite 实验前按需安装 |
| `temporalio` / `temporal` CLI | 未安装 | Phase 3 已提供零依赖模拟器，第 15 天前再安装 |

> [!NOTE]
> **版本差异提示**：
> 1. 手册 5.7 的示例代码使用了新版 LangGraph 的 `durability="sync"` 参数；本机 `langgraph 0.2.76` 的 `CompiledStateGraph.invoke()` 尚无该参数；
> 2. `langgraph 0.2.76` 中 `interrupt()` 触发后，中断载荷位于 `graph.get_state(cfg).tasks[i].interrupts`，而非返回字典的 `"__interrupt__"` 字段。  
> [04_interrupt_and_hitl.py](file:///Users/ywj/demo_code/agent_learning/phase2_langgraph/04_interrupt_and_hitl.py) 与 [05_github_learning_agent.py](file:///Users/ywj/demo_code/agent_learning/phase2_langgraph/05_github_learning_agent.py) 均已做兼容处理。升级新版 LangGraph 后可对比实验 `durability="sync" / "async" / "exit"`。

---

## 二、代码目录总览

```text
agent_learning/
├── Agent_Runtime_Workflow_Engine.md      # 原始深度学习手册
├── LEARNING_PLAN.md                      # 本文档：学习规划与实验打卡表
├── phase1_runtime/                       # 第一阶段（零依赖，立即可跑）
│   ├── state_machine.py                  # Day 1: 有限状态机 + Guard + 审计历史
│   ├── task_queue.py                     # Day 2/6: SQLite 队列 + CAS + Lease + Fencing Token
│   ├── retry.py                          # Day 3: 指数退避 + Jitter + 超时 + 重试预算
│   ├── checkpoint.py                     # Day 4: SQLite Checkpoint + Pending Writes + Event Store
│   ├── idempotency.py                    # Day 6: Idempotency Key + Transactional Outbox
│   └── mini_engine.py                    # Day 5/7: Mini Workflow Engine（支持跨进程崩溃恢复）
├── phase2_langgraph/                     # 第二阶段（兼容 langgraph 0.2.76，立即可跑）
│   ├── 01_basic_graph_and_loop.py        # Day 8-9: StateGraph + 条件路由 + 循环预算
│   ├── 02_reducer_and_superstep.py       # Day 10: Reducer + 静态并行 + Send 动态 fan-out
│   ├── 03_checkpoint_and_history.py      # Day 11: MemorySaver + get_state_history + 重放副作用
│   ├── 04_interrupt_and_hitl.py          # Day 12: Interrupt 反例 vs 正解（+ SqliteSaver 入口）
│   └── 05_github_learning_agent.py       # Day 13-14: 综合实战（并行 + 评估闭环 + 审批 + 幂等落库）
├── phase3_temporal/                      # 第三阶段（模拟器立即可跑；SDK 需第 15 天前安装）
│   ├── replay_simulator.py               # Day 16: 零依赖 Event History / Replay / 非确定性冲突模拟
│   ├── saga_example.py                   # Day 19: 零依赖 Saga 逆序补偿模拟
│   ├── activities.py                     # Day 15/17: Temporal Activity + Heartbeat + NonRetryable
│   ├── workflows.py                      # Day 15/18: Signal + Query + Update + Timeout 分层
│   ├── worker.py                         # Day 15: Temporal Worker 启动脚本
│   ├── client.py                         # Day 15/18: Client CLI（start/query/approve/update-approve）
│   └── README.md                         # Temporal 安装与故障恢复实验说明
└── tests/                                # 验收测试（pytest，立即可跑）
    ├── test_state_machine.py
    ├── test_checkpoint.py
    ├── test_idempotency.py
    ├── test_recovery.py                  # 含并发 CAS、Fencing Token、硬崩溃恢复、预算熔断
    └── test_self_test.py                 # 自测题库、错题本、评分器与参考答案校验
```

> **配套知识自测项目**：见 [self_test/README.md](file:///Users/ywj/demo_code/agent_learning/self_test/README.md)，包含 28 道客观题（单选/多选/判断 + 错题本）、10 道手册 15.2 工程复盘自评题以及 4 道带自动评测的动手编程挑战。

---

## 三、21 天深度学习规划

### 第一阶段（Day 1–7）：运行时底层原理（纯 Python + SQLite）

**阶段目标**：不依赖任何 Agent 框架，亲手理解状态合法性、并发领取、租约、退避重试、持久化快照、幂等写入和跨进程崩溃恢复。

| 天数 | 对应手册 | 核心代码与练习 | 验收产出 |
|---|---|---|---|
| [ ] Day 1 | 第 2–3 章 | 运行 [state_machine.py](file:///Users/ywj/demo_code/agent_learning/phase1_runtime/state_machine.py)；尝试新增 `PAUSED` 状态与对应 Guard | 能说清 `State / Event / Guard / Terminal State`；`test_state_machine.py` 通过 |
| [ ] Day 2 | 第 3.4 节 | 运行 [task_queue.py](file:///Users/ywj/demo_code/agent_learning/phase1_runtime/task_queue.py)；阅读 `claim_next` 与 `claim_by_id_cas` SQL | 理解无条件 UPDATE 为何会重复领取；能解释 Lease 与 Heartbeat |
| [ ] Day 3 | 第 8.2–8.3 节 | 运行 [retry.py](file:///Users/ywj/demo_code/agent_learning/phase1_runtime/retry.py)；对比 `jitter_ratio=0` 与 `0.2`、尝试触发 `total_budget_s` | 理解退避公式、Jitter 与 `NonRetryableError`；记住超时不等于旧线程已停止 |
| [ ] Day 4 | 第 5.1–5.6 节 | 运行 [checkpoint.py](file:///Users/ywj/demo_code/agent_learning/phase1_runtime/checkpoint.py)；区分 `checkpoints`、`pending_writes`、`events` 三张表 | 能区分 Checkpoint、Short/Long-term Memory、Business State、Artifact Store |
| [ ] Day 5 | 第 5.2 节 | 执行下方 `mini_engine.py` 跨进程硬崩溃实验（`--hard-crash`） | 亲眼验证新 Worker 跳过 `analyze_repo`、从 Checkpoint 继续执行 |
| [ ] Day 6 | 第 3.4、8.1 节 | 运行 [idempotency.py](file:///Users/ywj/demo_code/agent_learning/phase1_runtime/idempotency.py)；阅读 [test_recovery.py](file:///Users/ywj/demo_code/agent_learning/tests/test_recovery.py) 的 Fencing Token 用例 | 理解为何“先查后写”无法防并发竞态，掌握 `UNIQUE` + `Outbox` |
| [ ] Day 7 | 第 13 章 | 通读 [mini_engine.py](file:///Users/ywj/demo_code/agent_learning/phase1_runtime/mini_engine.py)，画出数据流与表结构图，思考如何包一层 FastAPI | 完成 Phase 1 复盘；`pytest` 全部通过 |

**Day 5 跨进程崩溃恢复实验命令**：
```bash
python3 -m phase1_runtime.mini_engine start --db data/mini.db --task-id demo-1 --repo langchain-ai/langgraph
python3 -m phase1_runtime.mini_engine run   --db data/mini.db --crash-after extract_knowledge --hard-crash
# 等待 5 秒租约过期（或换个代码里传未来时间），再启动新进程恢复
sleep 6
python3 -m phase1_runtime.mini_engine run   --db data/mini.db
python3 -m phase1_runtime.mini_engine approve --db data/mini.db --task-id demo-1 --decision true
python3 -m phase1_runtime.mini_engine run   --db data/mini.db
python3 -m phase1_runtime.mini_engine status --db data/mini.db --task-id demo-1
```

---

### 第二阶段（Day 8–14）：深入 LangGraph（Agent Graph 运行时）

**阶段目标**：掌握 `StateGraph`、Reducer、Pregel Superstep、Checkpointer、Time-Travel 重放与 `interrupt()` 人工审批陷阱。

| 天数 | 对应手册 | 核心代码与练习 | 验收产出 |
|---|---|---|---|
| [ ] Day 8 | 第 4.1–4.2 节 | 运行 [01_basic_graph_and_loop.py](file:///Users/ywj/demo_code/agent_learning/phase2_langgraph/01_basic_graph_and_loop.py)，对照手册 4.2 Mermaid 图 | 能解释 `Node / Edge / Conditional Edge` |
| [ ] Day 9 | 第 4.2 节 | 修改 `max_iterations` 与评估规则，验证循环退出边界 | 理解为何必须由确定性代码约束循环次数与预算 |
| [ ] Day 10 | 第 4.3–4.4 节 | 运行 [02_reducer_and_superstep.py](file:///Users/ywj/demo_code/agent_learning/phase2_langgraph/02_reducer_and_superstep.py)；试着把 `logs` 去掉 `Annotated[..., operator.add]` 观察并行冲突 | 理解 Superstep 边界与 Reducer 合并语义 |
| [ ] Day 11 | 第 5.3–5.5 节 | 运行 [03_checkpoint_and_history.py](file:///Users/ywj/demo_code/agent_learning/phase2_langgraph/03_checkpoint_and_history.py)；对比 `invoke(None, snap.config)` 与 `invoke(new_input, config)` | 明确 `Thread / Run / Checkpoint` 关系，理解重放不会撤销外部副作用 |
| [ ] Day 12 | 第 5.7–5.8 节 | 运行 [04_interrupt_and_hitl.py](file:///Users/ywj/demo_code/agent_learning/phase2_langgraph/04_interrupt_and_hitl.py)，对比反例与正解中邮件发送次数 | 记住 `interrupt()` 恢复是从节点开头重跑；绝不在审批节点内做非幂等副作用 |
| [ ] Day 13 | 第 5.7、11 章 | 安装 `langgraph-checkpoint-sqlite` 并跑 `--sqlite start/status/approve`；选读 `checkpoint-sqlite` / `checkpoint-postgres` 源码结构 | 能跨进程恢复 LangGraph 任务，并理解 Pending Writes 表设计 |
| [ ] Day 14 | 第 4、10 章 | 运行并扩展 [05_github_learning_agent.py](file:///Users/ywj/demo_code/agent_learning/phase2_langgraph/05_github_learning_agent.py)（例如：拒绝后带 `feedback` 回到 `generate_plan` 修订！） | 完成一个带反思闭环 + 人工审批 + 幂等落库的 GitHub Learning Agent |

---

### 第三阶段（Day 15–21）：深入 Temporal 与生产架构选型

**阶段目标**：理解 Event Sourcing / Deterministic Replay、Workflow 与 Activity 分层、Signal/Query/Update、Saga 补偿，以及 LangGraph 与 Temporal 的职责边界。

| 天数 | 对应手册 | 核心代码与练习 | 验收产出 |
|---|---|---|---|
| [ ] Day 15 | 第 6–7 章 | 安装 `temporal` CLI 与 `temporalio`；按 [phase3_temporal/README.md](file:///Users/ywj/demo_code/agent_learning/phase3_temporal/README.md) 跑通 `worker.py` + `client.py` | 能在 Temporal Web UI 中查看 Workflow 状态与 Event History |
| [ ] Day 16 | 第 6.5–6.6 节 | 先运行 [replay_simulator.py](file:///Users/ywj/demo_code/agent_learning/phase3_temporal/replay_simulator.py)，再对照 Web UI 真实 Event History | 能解释为何 Workflow 不能直接调 LLM/随机/实时钟 |
| [ ] Day 17 | 第 8.2–8.3 节 | 阅读 [activities.py](file:///Users/ywj/demo_code/agent_learning/phase3_temporal/activities.py) 的 Heartbeat 与 `ApplicationError(non_retryable=True)`；实验把超时调小观察重试 | 能区分 `Schedule-to-Start / Start-to-Close / Schedule-to-Close / Heartbeat` |
| [ ] Day 18 | 第 6.3、7.3 节 | 阅读 [workflows.py](file:///Users/ywj/demo_code/agent_learning/phase3_temporal/workflows.py)；实验 `query / approve / reject / update-approve` | 能说清 `Signal / Query / Update` 各自适用场景 |
| [ ] Day 19 | 第 8.4、6.6 节 | 运行 [saga_example.py](file:///Users/ywj/demo_code/agent_learning/phase3_temporal/saga_example.py)；阅读手册 11.3 的 Workflow Versioning 文档 | 理解补偿失败处理、不可逆操作审批及版本兼容 |
| [ ] Day 20 | 第 9–10 章 | 按手册 10.2 思考并设计：`Temporal Workflow -> Activity -> LangGraph` 的边界与幂等恢复方案 | 能判断何时单用 LangGraph、何时必须引入 Temporal |
| [ ] Day 21 | 第 13–15 章 | 对照手册 13.3 的 10 条验收标准与 15.2 的 10 个工程问题做口头/书面复盘 | 完成知识体系闭环（可选进阶：加 FastAPI + PostgreSQL + 真实 LLM） |

---

## 四、常用命令速查

```bash
# 运行全部自动化验收测试（包含并发 CAS、Fencing Token、硬崩溃恢复、预算熔断）
pytest -v

# Phase 1 独立演示
python3 -m phase1_runtime.state_machine
python3 -m phase1_runtime.retry
python3 -m phase1_runtime.task_queue
python3 -m phase1_runtime.checkpoint
python3 -m phase1_runtime.idempotency

# Phase 2 LangGraph 演示（兼容当前 0.2.76）
python3 phase2_langgraph/01_basic_graph_and_loop.py
python3 phase2_langgraph/02_reducer_and_superstep.py
python3 phase2_langgraph/03_checkpoint_and_history.py
python3 phase2_langgraph/04_interrupt_and_hitl.py
python3 phase2_langgraph/05_github_learning_agent.py

# Phase 3 零依赖模拟器
python3 phase3_temporal/replay_simulator.py
python3 phase3_temporal/saga_example.py
```

---

## 五、每日学习记录模板（复用手册 12 章）

| 项目 | 记录 |
|---|---|
| 日期 / Day | |
| 今日目标 | |
| 新掌握的概念 | |
| 阅读源码位置 | |
| 实验、代码与测试结果 | |
| 遇到的异常与修复 | |
| 尚未解决的问题 | |
| 明日计划 | |
