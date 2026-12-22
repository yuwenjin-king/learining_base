# Agent Runtime + Workflow Engine 深度学习手册

> **核心主题**：LangGraph、Temporal、任务状态机、Checkpoint、Durable Execution  
> **适用对象**：AI Agent 工程师、后端工程师、分布式系统开发者  
> **统一实践案例**：GitHub 项目知识学习 Agent  
> **整理日期**：2026-12-23

## 目录

1. [核心知识地图](#一核心知识地图)
2. [Agent Runtime 的原理](#二agent-runtime-的原理)
3. [任务状态机](#三任务状态机task-state-machine)
4. [深入理解 LangGraph](#四深入理解-langgraph)
5. [深入理解 Checkpoint](#五深入理解-checkpoint)
6. [深入理解 Temporal](#六深入理解-temporal)
7. [Temporal 实战](#七temporal-实战可靠学习任务)
8. [可靠执行的工程难点](#八workflow-engine-最重要的工程难点)
9. [LangGraph 与 Temporal 对比](#九langgraph-与-temporal-深度对比)
10. [生产级架构与技术选型](#十生产级-agent-runtime-架构设计)
11. [GitHub 源码阅读与资料](#十一github-源码阅读与参考资料)
12. [21 天学习路线](#十二21-天深度学习路线)
13. [Mini Agent Runtime 实战项目](#十三最终实战项目mini-agent-runtime)
14. [知识自测与答案](#十四知识自测与答案)
15. [总结与复习清单](#十五最终知识体系与复习清单)

---

## 一、核心知识地图

在普通 LLM 应用的基础上，Agent Runtime 与 Workflow Engine 让系统具备可持久化、可恢复、可观测、长期运行的能力。学习目标不仅是调用框架 API，更是理解执行语义、持久化边界、分布式调度和业务一致性。

```mermaid
flowchart TB
    APP["AI Agent Application<br/>研究助手 · Coding Agent · 自动化 · 多 Agent"]
    subgraph AR["Agent Runtime — 典型技术：LangGraph"]
        LOOP["Agent Loop"]
        LLM["LLM / Tool Calling"]
        CTX["Context Management"]
        ROUTE["Planning and Routing"]
    end
    subgraph WE["Workflow Engine — 典型技术：Temporal"]
        SCHED["Task Scheduling"]
        FSM["State Machine"]
        RETRY["Retry and Timeout"]
        DUR["Durable Execution"]
        HITL["Human-in-the-loop"]
        HIST["Event History"]
    end
    APP --> AR
    AR --> WE
    WE --> CP[Checkpoint]
    WE --> TQ[Task Queue]
    WE --> DB[State Store]
```

> 这是可选的一种分层架构，并非所有 Agent 都需要同时使用 LangGraph 和 Temporal；两者有一定能力重叠，实际依赖方向取决于编排方案。

| 层次 | 核心知识 | 应掌握的能力 |
|---|---|---|
| L1 | Agent Runtime | 理解 Agent 如何持续执行 |
| L2 | State Machine | 建模任务生命周期、状态转换与并发 |
| L3 | LangGraph | 构建有循环、分支与并行的 Agent Graph |
| L4 | Checkpoint | 实现持久化、中断、恢复和历史调试 |
| L5 | Temporal | 实现可靠的分布式任务编排 |

---

## 二、Agent Runtime 的原理

### 2.1 从普通 LLM 应用到 Agent Runtime

普通 LLM 应用可以只有一次请求和响应：

```python
response = llm.invoke(user_input)
return response
```

而 Agent 需要根据行动结果持续决策：

```python
while not finished:
    action = llm.decide(state)
    observation = execute_tool(action)
    state = update_state(state, observation)
```

```mermaid
flowchart TD
    A[Task / Goal] --> B[Reason / Plan]
    B --> C[Action / Tool Call]
    C --> D[Observation]
    D --> E[Update State]
    E --> F{达到目标或预算?}
    F -->|否| B
    F -->|是| G[Finish]
```

如果 Coding Agent 已经分析了 50 个文件、修改代码并等待测试，服务器突然崩溃，而运行状态仅存在内存中，任务可能要重新开始。仅实现循环并不等于具备生产级运行时。

**Agent Runtime 是管理 Agent 决策与执行全过程的运行时系统。**

### 2.2 核心模块

| 模块 | 职责 |
|---|---|
| Execution Loop | 迭代执行、停止判断 |
| State Manager | 任务状态、消息、中间结果 |
| Router | 确定下一节点 |
| Tool Executor | 工具、API、代码执行 |
| Scheduler | 调度与并发控制 |
| Checkpoint Manager | 保存与恢复进度 |
| Retry Manager | 异常、超时、重试 |
| Event Bus | 传播执行事件 |
| Memory Manager | 上下文与记忆管理 |
| Observability | 日志、追踪、成本、指标 |

三个概念应明确区分：

- **LLM**：提供推理和生成能力。
- **Agent Runtime**：管理 Agent 决策与工具执行。
- **Workflow Engine**：可靠推进任务编排，特别是长时间、跨服务、分布式业务流程。

---

## 三、任务状态机（Task State Machine）

### 3.1 状态机的本质

状态机可表示为：

$$
s_{t+1}=\delta(s_t,e_t)
$$

- 当前状态 $s_t$；
- 事件 $e_t$；
- 状态转换函数 $\delta$；
- 下一状态 $s_{t+1}$。

```mermaid
stateDiagram-v2
    [*] --> CREATED
    CREATED --> QUEUED: 提交
    QUEUED --> RUNNING: Worker 领取
    RUNNING --> RETRY_WAIT: 暂时故障
    RETRY_WAIT --> QUEUED: 退避等待结束
    RETRY_WAIT --> FAILED: 重试耗尽
    RUNNING --> WAITING_INPUT: 等待审批
    WAITING_INPUT --> RUNNING: 收到有效输入
    RUNNING --> SUCCEEDED: 完成
    RUNNING --> FAILED: 不可恢复失败
    CREATED --> CANCELLED: 取消
    QUEUED --> CANCELLED: 取消
    RUNNING --> CANCELLED: 确认取消
    WAITING_INPUT --> CANCELLED: 取消
    RETRY_WAIT --> CANCELLED: 取消
    SUCCEEDED --> [*]
    FAILED --> [*]
    CANCELLED --> [*]
```

### 3.2 核心概念

| 概念 | 示例 |
|---|---|
| State | RUNNING |
| Event | TOOL_CALL_FAILED |
| Transition | RUNNING → RETRY_WAIT |
| Guard | attempts < max_attempts |
| Action | 记录错误、安排重试 |
| Terminal State | SUCCEEDED、FAILED、CANCELLED |

关键问题：合法转换是什么？前置条件是什么？状态与业务写入是否一致？重复事件会发生什么？

### 3.3 Python 最小状态机

```python
from enum import Enum


class Status(str, Enum):
    CREATED = "CREATED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    WAITING = "WAITING_INPUT"
    RETRY = "RETRY_WAIT"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


TRANSITIONS = {
    Status.CREATED: {Status.QUEUED, Status.CANCELLED},
    Status.QUEUED: {Status.RUNNING, Status.CANCELLED},
    Status.RUNNING: {
        Status.WAITING, Status.RETRY, Status.SUCCEEDED,
        Status.FAILED, Status.CANCELLED,
    },
    Status.WAITING: {Status.RUNNING, Status.CANCELLED},
    Status.RETRY: {Status.QUEUED, Status.FAILED, Status.CANCELLED},
}


def transition(current: Status, target: Status):
    if target not in TRANSITIONS.get(current, set()):
        raise ValueError(f"Invalid transition: {current} -> {target}")
    return target
```

此处是进程内转换验证，不包含持久化、事件去重或并发控制。

### 3.4 分布式任务领取

两个 Worker 同时领取同一任务，无条件更新无法防止重复领取：

```sql
UPDATE tasks
SET status = 'RUNNING'
WHERE id = 'task-001';
```

通过 CAS（Compare-and-Swap）条件更新：

```sql
UPDATE tasks
SET status = 'RUNNING',
    version = version + 1
WHERE id = 'task-001'
  AND status = 'QUEUED'
  AND version = 3
RETURNING *;
```

仅成功更新该行的 Worker 才能继续。还需要考虑 Worker 失去租约后的写入、业务操作重复，以及提交数据库后发送事件失败。

| 技术 | 解决的问题 |
|---|---|
| Optimistic Lock | 防止并发覆盖状态 |
| Lease | Worker 失效后任务可重新领取 |
| Heartbeat | 检测 Worker 或活动失去响应 |
| Fencing Token | 防止失去租约的旧 Worker 继续写入 |
| Idempotency Key | 防止重复业务副作用 |
| Transactional Outbox | 业务状态与待发送事件的一致性 |

### 3.5 State Machine、DAG、Agent Graph

```mermaid
flowchart LR
    subgraph D["DAG：无环"]
        A --> B
        A --> C
        B --> D1[Join]
        C --> D1
    end
    subgraph S["State Machine"]
        S1[Queued] --> S2[Running]
        S2 --> S3[Retry Wait]
        S3 --> S1
        S2 --> S4[Done]
    end
    subgraph G["Agent Graph"]
        A1[LLM] --> A2[Tool]
        A2 --> A1
        A1 --> A3[Finish]
    end
```

| 结构 | 特点 | 应用 |
|---|---|---|
| DAG | 有向无环图 | 数据处理、固定流水线 |
| State Machine | 事件与状态转换 | 订单、任务生命周期 |
| Agent Graph | 支持循环、动态路由 | 推理、反思、工具调用 |

这些结构可以组合，而非互斥。

---

## 四、深入理解 LangGraph

LangGraph 是面向有状态 Agent 的编排运行时，适合混合确定性代码和 LLM 驱动的决策。

### 4.1 核心抽象

| 抽象 | 作用 |
|---|---|
| State | 共享状态 |
| Node | 执行工作并返回状态更新 |
| Edge | 定义节点连接 |
| Conditional Edge | 根据状态选择下一节点 |
| Reducer | 合并状态更新 |
| Send | 动态分发工作，实现 fan-out |
| Command | 更新状态、路由或恢复 |
| Checkpointer | 持久化图状态 |

### 4.2 GitHub Learning Agent Graph

```mermaid
flowchart TD
    START --> Repo[分析 GitHub 仓库]
    Repo --> Knowledge[生成知识地图]
    Knowledge --> Plan[设计学习路径]
    Plan --> Eval{评估学习计划}
    Eval -->|不通过且预算允许| Plan
    Eval -->|通过| User{用户确认}
    Eval -->|预算耗尽| Fail[结束或转人工]
    User -->|要求修改| Plan
    User -->|批准| Save[幂等保存学习计划]
    User -->|拒绝| Fail
    Save --> END
    Fail --> END
```

LLM 负责分析、生成、评价；程序负责约束最大循环次数、成本预算、审批和异常处理。

### 4.3 State 与 Reducer

```python
import operator
from typing import Annotated, TypedDict


class AgentState(TypedDict, total=False):
    repo_url: str
    repo_summary: str
    learning_plan: str
    approved: bool
    iterations: int
    logs: Annotated[list[str], operator.add]


node_a_result = {"logs": ["代码结构分析完成"]}
node_b_result = {"logs": ["依赖分析完成"]}
```

普通字段通常使用新的值更新，而 logs 使用列表拼接作为 Reducer。多个并行节点写同一个普通字段且缺少合并规则时，可能发生并发状态更新冲突。并行更新不应依赖不受保证的顺序。

### 4.4 Pregel 与 Superstep

LangGraph 借鉴 Pregel 消息传递执行方式，按离散 Superstep 推进。并行节点可在同一轮执行；状态更新合并后供下一轮节点使用。

```mermaid
flowchart TD
    subgraph S1["Superstep 1"]
        A[读取任务输入]
    end
    subgraph S2["Superstep 2"]
        B[分析代码]
        C[分析依赖]
        D[分析文档]
        R[Reducer 合并更新]
        B --> R
        C --> R
        D --> R
    end
    subgraph S3["Superstep 3"]
        E[生成学习计划]
    end
    A --> B
    A --> C
    A --> D
    R --> E
```

Superstep 决定了并行执行粒度、状态可见性、Checkpoint 边界与错误恢复粒度。

---

## 五、深入理解 Checkpoint

### 5.1 Checkpoint 的本质

Checkpoint 是某一个可恢复执行位置及其相关状态的持久化记录，不仅是聊天记录或 status 字段。

示意结构（非真实 LangGraph 存储表的完整格式）：

```json
{
  "thread_id": "github-learning-001",
  "checkpoint_id": "cp-003",
  "step": 3,
  "state": {
    "repo_url": "https://github.com/example/project",
    "repo_summary": "Repository analyzed",
    "learning_plan": "14-day plan",
    "approved": false
  },
  "next": ["request_approval"],
  "graph_version": "v1"
}
```

### 5.2 故障恢复模拟

假设顺序为：分析仓库 → 生成知识地图 → 生成学习计划 → 保存学习记录，每个完成步骤均已同步持久化。

| 崩溃发生于 | 恢复时跳过 | 重新执行 |
|---|---|---|
| 分析仓库 | 无 | 分析仓库 |
| 生成知识地图 | 分析仓库 | 生成知识地图 |
| 生成学习计划 | 分析仓库、知识地图 | 生成学习计划 |
| 保存学习记录 | 前三个步骤 | 保存学习记录 |

```mermaid
flowchart LR
    A[分析仓库] --> C1[(CP 1)]
    C1 --> B[生成知识地图]
    B --> C2[(CP 2)]
    C2 --> C[生成学习计划]
    C --> X[Worker 崩溃]
    X -.读取 CP 2.-> R[新 Worker]
    R --> C3[重新生成学习计划]
    C3 --> D[(CP 3)]
    D --> E[保存学习记录]
```

注意：未完成的操作可能已经产生外部副作用，恢复时仍需幂等保护。

### 5.3 LangGraph Checkpoint 机制

每个 Superstep 边界形成可恢复状态快照；同一轮已成功节点的中间写入（Pending Writes）也可持久化。并行节点失败后，已成功且写入已保存的其他节点不必再次计算。

| Superstep（业务示意） | 内容 | 持久化内容 |
|---|---|---|
| 0 | 接收任务 | 初始输入 |
| 1 | 仓库分析 | 仓库分析结果 |
| 2 | 并行模块分析 | 模块知识 |
| 3 | 生成计划 | 学习计划 |
| 4 | 等待审批 | 恢复所需状态 |
| 5 | 完成 | 最终结果 |

### 5.4 Thread、Run、Checkpoint

```mermaid
flowchart TD
    T[Thread: github-learning-001]
    T --> R1[Run A]
    T --> R2[Run B]
    R1 --> C1[Checkpoint 1]
    C1 --> C2[Checkpoint 2]
    C2 --> C3[Checkpoint 3]
    R2 --> C4[Checkpoint 4]
    C3 -.延续状态.-> C4
```

- Thread：可连续维护状态的执行上下文。
- Run：一次图调用或执行过程。
- Checkpoint：恢复位置。
- Checkpoint Namespace：主图及子图的持久化空间。

同一个 thread_id 并不意味着每次调用都自动恢复：调用输入决定具体行为。

| 意图 | 调用 |
|---|---|
| 提交新输入 | graph.invoke(input, config) |
| 错误后继续未完成工作 | graph.invoke(None, config) |
| 恢复人工中断 | graph.invoke(Command(resume=answer), config) |
| 查看状态 | graph.get_state(config) |
| 查看历史 | graph.get_state_history(config) |
| 从历史快照重新执行之后的节点 | graph.invoke(None, snapshot.config) |

从旧 Checkpoint 重放可能重新执行其后的模型调用和外部操作，必须防止副作用重复。重放并不撤销外部世界已发生的动作。

### 5.5 Durability 模式

| 模式 | 持久化时机 | 特点 |
|---|---|---|
| sync | 下一步开始前同步写入 | 较强恢复能力、增加延迟 |
| async | 下一步执行时后台写入 | 性能和可靠性折中，崩溃可能丢失最近写入 |
| exit | 本次图执行退出时 | 写入较少，中途崩溃可能丢失进度 |

实际可靠性依赖持久化后端；内存 Checkpointer 无法跨进程恢复。

### 5.6 Checkpoint 与 Memory 的区别

| 数据 | 作用 | 典型内容 |
|---|---|---|
| Checkpoint | 恢复当前执行 | 状态、执行位置 |
| Short-term Memory | 当前交互上下文 | 对话消息 |
| Long-term Memory | 跨会话知识 | 用户偏好、长期事实 |
| RAG Knowledge Base | 检索外部知识 | 文档、向量索引 |
| Business State | 业务真实状态 | 学习记录、订单 |
| Artifact Store | 大体积产物 | 文件、代码、报告 |

生产系统应按用途组合数据库、对象存储及向量数据库，不应将所有数据塞入 Checkpoint。

### 5.7 实战：跨进程恢复的 LangGraph

安装：

```bash
pip install -U langgraph langgraph-checkpoint-sqlite
```

文件：agent.py

```python
import sys
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.sqlite import SqliteSaver


class State(TypedDict, total=False):
    repo: str
    plan: str
    approved: bool
    result: str


def generate_plan(state: State):
    print("正在生成学习计划")
    return {"plan": f"学习 {state['repo']}：架构、源码、测试"}


def request_approval(state: State):
    decision = interrupt({
        "question": "是否确认学习计划？",
        "plan": state["plan"],
    })
    return {"approved": decision is True}


def finish(state: State):
    return {
        "result": (
            "学习计划已确认"
            if state["approved"]
            else "学习计划已拒绝"
        )
    }


builder = StateGraph(State)
builder.add_node("generate", generate_plan)
builder.add_node("approval", request_approval)
builder.add_node("finish", finish)
builder.add_edge(START, "generate")
builder.add_edge("generate", "approval")
builder.add_edge("approval", "finish")
builder.add_edge("finish", END)

config = {"configurable": {"thread_id": "learning-001"}}

with SqliteSaver.from_conn_string("checkpoints.db") as saver:
    graph = builder.compile(checkpointer=saver)

    if sys.argv[1] == "start":
        result = graph.invoke(
            {"repo": "langchain-ai/langgraph"},
            config,
            durability="sync",
        )
    elif sys.argv[1] == "approve":
        result = graph.invoke(
            Command(resume=True),
            config,
            durability="sync",
        )
    else:
        result = graph.get_state(config)

    print(result)
```

实验：

```bash
# 第一次执行，生成计划并暂停
python agent.py start

# 新进程查看状态
python agent.py status

# 新进程恢复任务
python agent.py approve
```

观察生成学习计划的节点是否仅运行一次，interrupt 是否可跨进程恢复。SQLite 用于本地实验，生产环境可考虑 PostgreSQL 后端，通过稳定 thread_id 与并发控制管理任务。

### 5.8 Interrupt 的易错点

被中断节点恢复时会从节点开头再次执行，并非保存了 Python 函数调用栈。

反例：

```python
def approval_node(state):
    send_email()  # 恢复时可能再次执行
    approved = interrupt("是否批准？")
    return {"approved": approved}
```

更好的结构：

```mermaid
flowchart LR
    A[准备操作] --> B[(Checkpoint)]
    B --> C[人工审批]
    C --> D{批准?}
    D -->|是| E[检查最新业务状态并幂等操作]
    D -->|否| F[结束]
```

拆分审批和外部副作用，并确保操作幂等；审批等待期间外部状态也可能已改变。

---

## 六、深入理解 Temporal

### 6.1 为什么需要 Temporal？

一个学习项目可能需要拉取源码、分析数千文件、生成知识图谱、等待审批、每天派发任务并持续记录进度，生命周期可能长达数月。

Temporal 是提供分布式持久化执行（Durable Execution）的工作流平台，使 Worker 进程重启或外部依赖暂时故障后可以继续推进业务流程。核心不是简单运行 Python 函数，而是持久化其编排执行历史并调度实际操作。

### 6.2 整体架构

```mermaid
flowchart TD
    API[Client / API Server] --> FE[Frontend Service]
    subgraph TS["Temporal Server"]
        FE --> HIS[History Service]
        FE --> MATCH[Matching Service]
        HIS --> MATCH
        HIS --> DB[(Persistence: History, Mutable State, Tasks)]
        MATCH --> DB
        INTERNAL[Internal Worker Service]
    end
    WW[Workflow Worker] -->|轮询任务与报告命令| FE
    AW[Activity Worker] -->|轮询任务与报告结果| FE
    AW --> EXT[LLM / Tool / API / DB]
```

Frontend 负责入口校验、路由等；History 管理执行历史、状态及定时器；Matching 提供面向业务 Worker 的 Task Queue 匹配；内部 Worker Service 负责系统后台工作。业务 Worker 由应用部署，可以水平扩展。

### 6.3 核心概念

| 概念 | 作用 |
|---|---|
| Workflow | 定义完整业务流程 |
| Activity | 执行实际业务操作 |
| Worker | 执行 Workflow Task 或 Activity Task |
| Task Queue | 任务路由与派发 |
| Event History | 持久化执行事件 |
| Workflow ID | 业务级标识 |
| Run ID | 某个具体 Run 的标识 |
| Signal | 异步发送外部事件 |
| Query | 读取 Workflow 状态 |
| Update | 请求并等待状态操作结果 |
| Timer | 持久化定时等待 |
| Child Workflow | 子工作流 |
| Continue-As-New | 携带必要状态进入新 Run，控制历史增长 |

### 6.4 Workflow 与 Activity

| 维度 | Workflow | Activity |
|---|---|---|
| 责任 | 决定做什么 | 实际完成操作 |
| 典型内容 | 顺序、分支、循环、等待、调度 | LLM、API、数据库、文件、工具 |
| 确定性 | 必须兼容历史重放 | 允许非确定性和外部 I/O |
| 失败恢复 | 重放历史，恢复逻辑状态 | 根据策略重试未确认或失败操作 |

### 6.5 Event History 与 Replay

简化历史事件示例（省略大量内部事件，并非完整真实 Event History）：

```text
WorkflowExecutionStarted
WorkflowTaskCompleted
ActivityTaskScheduled: analyze_repo
ActivityTaskStarted
ActivityTaskCompleted: repo_summary
ActivityTaskScheduled: generate_plan
ActivityTaskStarted
ActivityTaskCompleted: learning_plan
WorkflowExecutionSignaled: approve
ActivityTaskScheduled: save_plan
ActivityTaskCompleted
WorkflowExecutionCompleted
```

```mermaid
sequenceDiagram
    participant W as Worker
    participant T as Temporal Service
    participant A as Activity Worker
    W->>T: Schedule analyze_repo
    T->>A: Dispatch activity
    A-->>T: repo_summary
    Note over T: 保存 Activity 完成事件
    W->>T: Schedule generate_plan
    T->>A: Dispatch activity
    A-->>T: learning_plan
    Note over W: Worker 崩溃或缓存丢失
    T->>W: 新 Worker 接收历史
    Note over W: Replay 编排逻辑，复用已记录结果
    W->>T: Schedule save_plan
    T->>A: Dispatch activity
```

Replay 重新运行 Workflow 编排逻辑，利用历史中的结果重建状态；不会因为 Replay 再次执行已经记录完成结果的 Activity。尚未确认完成的 Activity 则可能按失败策略重试。

### 6.6 确定性：为什么 Workflow 不应直接调用 LLM？

反例：

```python
import random

if random.random() > 0.5:
    await run_task_a()
else:
    await run_task_b()
```

第一次执行选择 A，重放选择 B，可能导致命令序列和历史不一致。

避免直接在 Workflow 中进行任意外部 I/O、LLM 调用、数据库查询、使用普通随机数与系统实时钟。外部操作放进 Activity，并使用 SDK 提供的确定性时间、随机数及定时器接口。

长期运行的 Workflow 还需要考虑部署升级时的历史兼容性。通过 SDK 支持的版本管理机制及 Replay 测试来保护旧任务。

---

## 七、Temporal 实战：可靠学习任务

### 7.1 安装

安装 Temporal CLI 后启动本地开发服务：

```bash
temporal server start-dev
```

另一个终端安装 Python SDK：

```bash
pip install temporalio
```

### 7.2 activities.py

以下为教学模拟，不真实调用 GitHub、LLM 或业务数据库。

```python
from temporalio import activity


@activity.defn
async def analyze_repo(repo: str) -> str:
    # 实际项目中可读取 GitHub API 和源码
    return f"Architecture analysis of {repo}"


@activity.defn
async def generate_plan(summary: str) -> str:
    # 实际项目中可调用 LLM
    return f"14-day learning plan: {summary}"


@activity.defn
async def save_plan(plan: str) -> str:
    # 仅模拟保存；生产环境需要幂等数据库写入
    return f"Saved: {plan}"
```

### 7.3 workflows.py

```python
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from activities import analyze_repo, generate_plan, save_plan


@workflow.defn
class LearningWorkflow:

    def __init__(self):
        self.approved = None

    @workflow.signal
    def approve(self, decision: bool):
        if self.approved is None:
            self.approved = decision

    @workflow.run
    async def run(self, repo: str) -> str:
        options = {
            "start_to_close_timeout": timedelta(minutes=2),
            "schedule_to_close_timeout": timedelta(minutes=10),
            "retry_policy": RetryPolicy(maximum_attempts=3),
        }

        summary = await workflow.execute_activity(
            analyze_repo, repo, **options
        )
        plan = await workflow.execute_activity(
            generate_plan, summary, **options
        )

        # 持久化等待外部审批
        await workflow.wait_condition(
            lambda: self.approved is not None
        )

        if not self.approved:
            return "Rejected"

        return await workflow.execute_activity(
            save_plan, plan, **options
        )
```

该等待不会要求一个业务 Worker 持续消耗计算资源等待。生产系统应考虑审批有效期、权限及超时处理。

### 7.4 worker.py

```python
import asyncio

from temporalio.client import Client
from temporalio.worker import Worker

from workflows import LearningWorkflow
from activities import analyze_repo, generate_plan, save_plan


async def main():
    client = await Client.connect("localhost:7233")

    worker = Worker(
        client,
        task_queue="learning-queue",
        workflows=[LearningWorkflow],
        activities=[analyze_repo, generate_plan, save_plan],
    )

    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
```

### 7.5 client.py

```python
import asyncio
import sys

from temporalio.client import Client
from workflows import LearningWorkflow


async def main():
    client = await Client.connect("localhost:7233")

    if sys.argv[1] == "start":
        handle = await client.start_workflow(
            LearningWorkflow.run,
            "langchain-ai/langgraph",
            id="learning-workflow-001",
            task_queue="learning-queue",
        )
        print(handle.id)

    elif sys.argv[1] == "approve":
        handle = client.get_workflow_handle(
            "learning-workflow-001"
        )
        await handle.signal(LearningWorkflow.approve, True)
        print(await handle.result())


if __name__ == "__main__":
    asyncio.run(main())
```

### 7.6 故障恢复实验

```bash
# 终端 1（Temporal Service 已启动）
python worker.py

# 终端 2
python client.py start
```

待 Workflow 等待审批后：

1. 停止 Worker，保持 Temporal Service 运行。
2. 重新启动 Worker。
3. 执行 `python client.py approve`。
4. 查看 Workflow 是否完成。
5. 在 Temporal Web UI 检查 Event History，并观察已确认的 Activity 是否不会因 Replay 重复调用。
6. 进一步将模拟 Activity 改成会暂时失败的版本，观察重试、超时与尝试次数。

---

## 八、Workflow Engine 最重要的工程难点

### 8.1 Idempotency（幂等性）

```mermaid
sequenceDiagram
    participant W as Worker
    participant X as 外部系统
    participant R as Runtime
    W->>X: 创建学习记录
    X->>X: 写入成功
    X-->>W: 返回成功
    Note over W,R: Worker 崩溃，完成结果未持久化
    R->>W: 重新调度尝试
    W->>X: 再次请求相同操作
    Note over X: 如果缺少去重会重复创建记录
```

外部业务成功与 Runtime 确认不是一个原子操作。Checkpoint、Event History 都不能单独保证外部副作用 exactly-once。Activity 可能运行多次（at-least-once 的执行语义，受重试策略与期限约束）。

使用稳定业务幂等键：

```python
idempotency_key = f"{task_id}:save_learning_plan"
```

数据库唯一约束：

```sql
CREATE UNIQUE INDEX unique_learning_operation
ON learning_records (idempotency_key);

INSERT INTO learning_records (idempotency_key, plan)
VALUES (:idempotency_key, :plan)
ON CONFLICT (idempotency_key)
DO NOTHING;
```

重复请求应读取并返回原操作结果。调用第三方 API 时，依赖该系统支持稳定幂等键、唯一业务标识或可靠的结果查询。单次本地“先查后写”不足以防止分布式竞态。如果不知道外部操作是否成功，应将结果视为未知，而不是直接视为失败。

### 8.2 Retry、Timeout、Heartbeat

| 机制 | 解决的问题 |
|---|---|
| Retry | 暂时故障 |
| Exponential Backoff | 抑制密集重试 |
| Jitter | 避免大量任务同时重试 |
| Timeout | 限制执行或等待时间 |
| Heartbeat | 检测长任务失去响应、携带进度 |
| Cancellation | 控制不再需要的工作 |
| Retry Budget | 避免无限尝试与成本失控 |

退避公式：

$$
delay_n=\min(cap,base\times factor^{n-1})
$$

例如 base=1 秒、factor=2、cap=30 秒，六次重试的等待为：

| 重试 | 等待（秒） |
|---:|---:|
| 1 | 1 |
| 2 | 2 |
| 3 | 4 |
| 4 | 8 |
| 5 | 16 |
| 6 | 30 |

累计等待 61 秒，不含执行耗时；教学示例未加入 Jitter。生产中应考虑限制总时间、可重试错误类型及最大尝试次数。

### 8.3 Temporal Timeout 层次

```mermaid
sequenceDiagram
    participant S as Temporal Service
    participant W as Activity Worker
    Note over S: Scheduled
    Note over S,W: Schedule-to-Start：排队上限
    S->>W: Start attempt 1
    Note over W: Start-to-Close：单次尝试上限
    W-->>S: 失败或超时
    Note over S: 退避等待
    S->>W: Start attempt 2
    W-->>S: Heartbeat (progress)
    W-->>S: Completed
    Note over S,W: Schedule-to-Close：整个 Activity 总时限
```

- Schedule-to-Start：排队到领取的时间上限；该类超时不会自动按普通 Activity Retry 策略重试回同一队列。
- Start-to-Close：单次尝试时间上限。
- Schedule-to-Close：包括排队和重试的 Activity 总时限。
- Heartbeat Timeout：长时间未收到心跳的允许上限。

超时不意味着旧 Worker 的代码一定停止；新旧尝试可能重叠。需要幂等、租约和取消处理。

### 8.4 Saga 补偿模式

```mermaid
flowchart TD
    A[创建学习任务] --> B[创建分析资源]
    B --> C[上传产物]
    C --> D[发布学习计划]
    D -->|成功| E[完成]
    D -->|失败且需补偿| F[撤销发布或标记失败]
    F --> G[清理本次上传产物]
    G --> H[释放分析资源]
```

跨服务操作不能简单依赖同一个数据库事务。Saga 对已产生副作用的步骤安排可重试、尽可能幂等的业务补偿。

- 补偿不是数据库自动回滚。
- 补偿自身也可能失败。
- 先判断未知结果，再决定是否重试或补偿。
- 不可逆操作优先经过审批或放到最后。

---

## 九、LangGraph 与 Temporal 深度对比

| 维度 | LangGraph | Temporal |
|---|---|---|
| 定位 | 有状态 Agent 图运行时 | 分布式持久化执行 |
| 模型 | State、Node、Edge | Workflow、Activity |
| 调度逻辑 | 图与动态路由 | 程序描述流程 |
| 恢复 | 状态快照、中间写入 | Event History、Replay |
| LLM 调用 | Node 或 Task | Activity |
| 循环 | 循环边、条件边 | 程序循环 |
| 人工审批 | Interrupt + Command | Signal / Update + Wait |
| 记忆 | Checkpointer、Store | Workflow 状态及外部存储 |
| 分布式调度 | 视部署方式而定 | 核心平台能力 |
| 长期执行 | 有状态 Agent | 特别适合跨天、跨月任务 |
| 重试与超时 | 节点级策略 | Activity / Workflow 策略 |
| 调试 | 状态历史、图、Trace | History、Replay、Web UI |

```mermaid
flowchart LR
    subgraph L["LangGraph：Snapshot Recovery"]
        LS1[State 1] --> LS2[State 2] --> LS3[State 3]
        LS3 --> LR[从 State 3 恢复后续工作]
    end
    subgraph T["Temporal：History Replay"]
        TE1[Event 1] --> TE2[Event 2] --> TE3[Event 3]
        TE3 --> TR[Replay 重建逻辑状态]
    end
```

这是恢复机制的概念比较，不意味着 Temporal 不维护运行中的状态，也不意味着 LangGraph 没有历史记录。

---

## 十、生产级 Agent Runtime 架构设计

### 10.1 GitHub Learning Agent 设计

```mermaid
flowchart TD
    API[Web / Agent API<br/>创建、查询、审批、取消]
    subgraph T["Temporal：长期业务编排"]
        R[仓库同步]
        AP[学习计划审批]
        DAILY[每日学习任务]
        RET[任务重试 / 恢复]
    end
    subgraph LG["LangGraph：Agent Runtime"]
        ANALYZE[Repository Analysis]
        KNOW[Knowledge Extraction]
        PLAN[Plan Generation]
        EVAL[Reflection and Evaluation]
        ANALYZE --> KNOW --> PLAN --> EVAL
        EVAL -->|预算允许且需修订| PLAN
    end
    API --> T
    T -->|Agent Activity| LG
    LG --> LLM[LLM Gateway]
    LG --> GIT[GitHub / Tools]
    LG --> SB[Code Sandbox]
    T --> BIZ[(PostgreSQL: 业务数据)]
    LG --> CP[(PostgreSQL: Checkpoint)]
    LG --> OBJ[(Object Storage: 源码和产物)]
    LG --> VDB[(Vector DB: 知识检索)]
    T -.监控.-> OBS[Temporal UI / OpenTelemetry / LangSmith]
    LG -.监控.-> OBS
```

职责边界：

- Temporal：端到端任务生命周期、跨服务编排、长期等待、定时任务。
- LangGraph：单次可控 AI 分析流程、动态工具调用与循环决策。
- PostgreSQL：业务状态、持久化图状态（分清数据所有者）。
- Object Storage / Vector DB：大型产物及检索知识。

### 10.2 集成模式与注意事项

教学示意（仅适用于已有未完成 Checkpoint 的 Graph）：

```python
@activity.defn
async def run_learning_agent(task_id: str):
    return await graph.ainvoke(
        None,
        {"configurable": {"thread_id": task_id}},
    )
```

真实实现需区分首次执行、任务已完成、失败后继续、等待人工输入，并传递稳定 task_id。外层 Activity 重试不可盲目重新提交初始输入；若内层 Graph 在等待人工审批，应明确由哪一层管理等待，避免重复调度。

如果使用 LangGraph 官方/Temporal 集成方式，先在 Temporal 官方 Python 示例库中阅读 langgraph_plugin，并验证对应版本的 API。

### 10.3 逐步演进

1. **Python + SQLite**：理解执行引擎底层、状态机、Checkpoint。
2. **LangGraph + PostgreSQL**：复杂 Agent Graph、可恢复状态、人工审批。
3. **Temporal + LangGraph**：需要复杂长周期编排、分布式可靠定时后再集成。

短任务未必需要引入完整分布式工作流平台；避免过度设计。

---

## 十一、GitHub 源码阅读与参考资料

### 11.1 推荐项目

| 项目 | 阅读重点 |
|---|---|
| [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph) | Graph 编译、Pregel 执行、Checkpoint 接口及存储 |
| [temporalio/temporal](https://github.com/temporalio/temporal) | 服务分层、History、Matching、Task Queue |
| [temporalio/samples-python](https://github.com/temporalio/samples-python) | Activity、Signal、Retry、Child Workflow、Continue-As-New、langgraph_plugin |
| [LangGraph SQLite Checkpoint](https://github.com/langchain-ai/langgraph/tree/main/libs/checkpoint-sqlite) | 本地持久化 |
| [LangGraph PostgreSQL Checkpoint](https://github.com/langchain-ai/langgraph/tree/main/libs/checkpoint-postgres) | 数据库持久化及中间写入 |

### 11.2 源码阅读顺序

| 阶段 | 模块 | 研究问题 |
|---|---|---|
| 1 | LangGraph Graph API | Graph 如何编译？ |
| 2 | Pregel Runtime | 节点如何调度，更新如何合并？ |
| 3 | Checkpoint | 状态如何序列化、选择恢复位置？ |
| 4 | checkpoint-postgres | 如何保存历史与中间更新？ |
| 5 | Temporal Python SDK | Workflow 与 Activity 如何通信？ |
| 6 | Temporal History Service | 如何通过日志推进状态？ |
| 7 | Temporal Matching Service | 如何将任务派发给 Worker？ |

建议沿一条真实执行链阅读，不要直接通读整个仓库。

### 11.3 官方文档

以下为本轮学习笔记所依据的官方参考资料。API 随版本演进，实践时应核对安装版本。

**LangGraph**

- [Overview](https://docs.langchain.com/oss/python/langgraph/overview)
- [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)
- [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- [Fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)

**Temporal**

- [Durable Execution](https://docs.temporal.io/durable-execution)
- [Event History](https://docs.temporal.io/encyclopedia/event-history)
- [Temporal Server](https://docs.temporal.io/temporal-service/temporal-server)
- [Activities](https://docs.temporal.io/activities)
- [Activity Definition](https://docs.temporal.io/activity-definition)
- [Retry Policies](https://docs.temporal.io/encyclopedia/retry-policies)
- [Detecting Activity Failures](https://docs.temporal.io/encyclopedia/detecting-activity-failures)
- [Python SDK](https://docs.temporal.io/develop/python)
- [Workflow Message Passing](https://docs.temporal.io/develop/python/workflows/message-passing)
- [Workflow Versioning](https://docs.temporal.io/develop/python/workflows/versioning)
- [Python Error Handling](https://docs.temporal.io/develop/python/best-practices/error-handling)
- [Workflow Replay Testing](https://docs.temporal.io/develop/python/best-practices/testing-suite)

---

## 十二、21 天深度学习路线

建议每天 2–3 小时，以代码实践为主。每一天完成后勾选任务，并填写学习记录。

### 第一阶段（Day 1–7）：运行时底层原理

- [ ] Day 1：实现有限状态机，验证非法转换。
- [ ] Day 2：实现任务队列与 Worker，观察任务领取。
- [ ] Day 3：实现 Retry、Timeout、Backoff，模拟暂时错误。
- [ ] Day 4：使用 SQLite 实现 Checkpoint。
- [ ] Day 5：杀死 Worker，并尝试恢复未完成任务。
- [ ] Day 6：实现幂等与并发领取，测试重复请求。
- [ ] Day 7：完成 Mini Workflow Engine，并写出架构图。

### 第二阶段（Day 8–14）：LangGraph

- [ ] Day 8：掌握 StateGraph、Node、Edge。
- [ ] Day 9：条件路由与 Agent Loop。
- [ ] Day 10：Reducer、Superstep、并行执行。
- [ ] Day 11：Checkpoint、Thread 和状态历史。
- [ ] Day 12：Interrupt、人工审批与恢复。
- [ ] Day 13：PostgreSQL 持久化和故障注入测试。
- [ ] Day 14：实现 GitHub Research Agent。

### 第三阶段（Day 15–21）：Temporal

- [ ] Day 15：运行 Worker、Workflow、Activity 示例。
- [ ] Day 16：阅读 Event History 并理解 Replay。
- [ ] Day 17：Retry、Timeout、Heartbeat 故障实验。
- [ ] Day 18：Signal、Query、Update。
- [ ] Day 19：Child Workflow、Saga、版本管理。
- [ ] Day 20：Temporal 与 LangGraph 集成。
- [ ] Day 21：完成可靠 Agent Runtime 项目。

### 每日学习记录模板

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

---

## 十三、最终实战项目：Mini Agent Runtime

先手写简化执行引擎，再用 LangGraph 和 Temporal 重构。

### 13.1 项目目录

```text
agent-runtime/
├── runtime/
│   ├── engine.py
│   ├── state_machine.py
│   ├── scheduler.py
│   ├── worker.py
│   ├── executor.py
│   └── retry.py
├── persistence/
│   ├── checkpoint.py
│   ├── event_store.py
│   └── repository.py
├── agent/
│   ├── graph.py
│   ├── state.py
│   ├── nodes.py
│   └── tools.py
├── workflows/
│   ├── activities.py
│   └── learning_workflow.py
├── api/
│   └── main.py
└── tests/
    ├── test_state_machine.py
    ├── test_checkpoint.py
    ├── test_idempotency.py
    └── test_recovery.py
```

### 13.2 核心 API

| Method & Path | 功能 |
|---|---|
| POST /tasks | 创建 Agent 任务 |
| GET /tasks/{id} | 查询状态 |
| GET /tasks/{id}/events | SSE 实时事件 |
| GET /tasks/{id}/checkpoints | 查询 Checkpoint 历史 |
| POST /tasks/{id}/resume | 提交人工输入或恢复未完成任务 |
| POST /tasks/{id}/cancel | 取消任务 |
| POST /tasks/{id}/retry | 重试符合条件的失败任务 |

### 13.3 验收标准（故障测试）

- [ ] Worker 执行过程中被杀死，任务能恢复。
- [ ] LLM API 暂时失败，按照策略重试。
- [ ] 重复创建请求不产生重复业务任务。
- [ ] 两个 Worker 同时领取任务时有并发保护。
- [ ] 外部写入成功但确认丢失，重复尝试不产生重复业务记录。
- [ ] 人工审批数小时不需要持续占用业务 Worker。
- [ ] Workflow 升级后旧任务能够兼容执行或重放。
- [ ] Agent 无限循环时按迭代、时间或成本预算终止。
- [ ] 无权限用户无法查看、恢复或批准他人的任务。
- [ ] 执行事件可追踪，日志和 Checkpoint 不暴露密钥等敏感信息。

---

## 十四、知识自测与答案

### Q1：Checkpoint 与聊天历史有什么区别？

A. 只保存 Prompt  
B. 保存可恢复的执行状态  
C. 只保存模型参数

**答案：B。** Checkpoint 包含图状态、后续执行位置等恢复信息，聊天历史只是可能包含的状态之一。

### Q2：为什么不能在 Temporal Workflow 中直接调用 LLM？

A. Temporal 不支持 Python  
B. LLM 调用可能破坏确定性重放  
C. Workflow 不允许参数

**答案：B。** LLM 与外部 I/O 应放入 Activity，历史记录结果后可供 Replay 使用。

### Q3：外部系统已写入成功，但 Worker 在报告完成前崩溃，怎么办？

A. 仅依赖 Checkpoint 保证不重复  
B. 直接无限重试  
C. 使用稳定幂等键，必要时查询实际结果

**答案：C。** 外部操作及 Runtime 确认不是同一个原子事务。

### Q4：LangGraph interrupt 恢复时，从哪里继续？

A. 从被中断节点开头重新执行  
B. 恢复 Python 内存调用栈  
C. 总是从 START 开始整个 Graph

**答案：A。** 节点内 interrupt 之前的操作可能重新执行，因此外部副作用要进行幂等保护。

### Q5：持续两个月的计划，每天需要调度任务并等待人工输入，哪个更适合外层编排？

A. 单次 HTTP 请求  
B. Temporal Workflow  
C. Python 内存 while 循环

**答案：B。** Temporal 特别适合长期定时、消息驱动与可靠恢复，但仍需可靠服务端持久化和足够的 Worker 资源。

---

## 十五、最终知识体系与复习清单

```mermaid
flowchart TD
    A[Agent Engineering] --> B[Agent Runtime]
    A --> C[Workflow Engine]
    B --> D[Agent Loop]
    B --> E[LangGraph]
    E --> F[Graph Execution]
    E --> G[State and Reducer]
    E --> H[Checkpoint]
    C --> I[Task State Machine]
    C --> J[Temporal]
    J --> K[Event History]
    J --> L[Deterministic Replay]
    J --> M[Workflow and Activity]
    H --> N[Durable Execution]
    L --> N
    I --> N
    N --> O[Fault Tolerance]
    O --> P[Idempotency]
    O --> Q[Retry and Timeout]
    O --> R[Recovery and Compensation]
```

### 15.1 十个核心关键词

- [ ] Finite State Machine
- [ ] Graph Execution
- [ ] Pregel / Superstep
- [ ] Checkpoint
- [ ] Durable Execution
- [ ] Event Sourcing
- [ ] Deterministic Replay
- [ ] Idempotency
- [ ] At-least-once Execution
- [ ] Saga Pattern

### 15.2 复习时必须回答的工程问题

- [ ] Worker 被杀死后，任务状态在哪里？如何恢复？
- [ ] 已完成的节点或 Activity 哪些会被重跑，哪些不会？
- [ ] Checkpoint 的同步与异步模式有什么取舍？
- [ ] 怎样判断某个任务已经产生外部业务副作用？
- [ ] 两个 Worker 同时执行同一任务，如何避免重复写入？
- [ ] Timeout 之后旧 Worker 是否一定停止？
- [ ] 审批等待期间外部状态变化，如何重新校验？
- [ ] 为什么 Temporal Workflow 需要确定性？代码升级如何保护旧历史？
- [ ] 如何平衡 Checkpoint / Event History 大小与恢复成本？
- [ ] 怎样区分 Agent 内层执行与业务外层编排的职责？

## 学习结论

先从零实现 Mini Workflow Engine，真正理解任务状态、并发领取、持久化、中断恢复、事件重放、重试和幂等问题，再用成熟框架重构。目标不是重复造轮子，而是理解框架为何设计成这样，并能够在真实项目中正确选型。

**整理说明**：本文将原对话中的示意图转换为 Mermaid、互动模拟转换为静态案例表、互动学习清单与自测转换为 Markdown 格式。GitHub 项目学习案例、Python 代码及技术选型均为教学示例；仓库分析、LLM 调用和业务写入仍为模拟代码，未部署或进行完整集成验证。
