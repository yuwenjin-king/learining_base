"""知识自测题库（覆盖手册第 1–15 章、5 道原题、10 个工程复盘问题）。

题型：
- single: 单选题
- multi: 多选题（输入如 AC 或 A,C）
- tf: 判断题（输入 T/F）

主题 (topic)：
- runtime: Agent Runtime 核心概念与边界
- fsm: 任务状态机、CAS、Lease、Fencing Token
- langgraph: StateGraph、Reducer、Superstep、Interrupt
- checkpoint: Checkpoint、Thread/Run、Durability、Memory 区分
- temporal: Workflow/Activity、Event History、Replay、确定性、Timeout
- reliability: 幂等、重试退避、Saga、架构选型
"""

from __future__ import annotations

from dataclasses import dataclass


TOPICS: dict[str, str] = {
    "runtime": "Agent Runtime 核心原理",
    "fsm": "任务状态机与并发控制",
    "langgraph": "LangGraph 图执行与 Interrupt",
    "checkpoint": "Checkpoint 与恢复语义",
    "temporal": "Temporal 与 Deterministic Replay",
    "reliability": "幂等、重试、Saga 与架构选型",
}


@dataclass(frozen=True)
class Question:
    qid: str
    topic: str
    qtype: str  # single | multi | tf
    prompt: str
    options: dict[str, str]
    answer: frozenset[str]
    explanation: str
    reference: str


@dataclass(frozen=True)
class ReviewQuestion:
    rid: str
    topic: str
    prompt: str
    key_points: tuple[str, ...]
    reference: str


QUESTIONS: tuple[Question, ...] = (
    # --- runtime ---
    Question(
        qid="RT-01",
        topic="runtime",
        qtype="single",
        prompt="在 LLM、Agent Runtime、Workflow Engine 三者职责区分中，Workflow Engine 最核心的职责是？",
        options={
            "A": "提供底层推理与文本生成能力",
            "B": "管理单个 Prompt 模板和向量嵌入",
            "C": "可靠推进长时间、跨服务、分布式业务流程的编排与恢复",
            "D": "替代关系型数据库保存所有大体积二进制文件",
        },
        answer=frozenset({"C"}),
        explanation="LLM 负责推理生成，Agent Runtime 管理 Agent 决策与工具循环，Workflow Engine 负责可靠推进跨服务/长周期任务编排。",
        reference="手册 2.2 | phase1_runtime/mini_engine.py",
    ),
    Question(
        qid="RT-02",
        topic="runtime",
        qtype="tf",
        prompt="判断：只要用 Python 写了一个 `while not finished: action = llm.decide(state)` 循环，就具备了生产级 Agent Runtime。",
        options={"T": "正确", "F": "错误"},
        answer=frozenset({"F"}),
        explanation="纯内存循环一旦进程崩溃就丢失全部进度，缺少持久化 Checkpoint、并发控制、重试预算、幂等保护与可观测性。",
        reference="手册 2.1",
    ),
    Question(
        qid="RT-03",
        topic="runtime",
        qtype="multi",
        prompt="多选：面对 Agent 可能陷入无限反思/工具调用循环的问题，生产级 Runtime 应由确定性代码约束哪些边界？",
        options={
            "A": "最大迭代次数（max_iterations / max_steps）",
            "B": "最大执行时间超时",
            "C": "成本/Token 预算上限",
            "D": "仅在 Prompt 里写一句“请不要死循环”",
        },
        answer=frozenset({"A", "B", "C"}),
        explanation="Prompt 无法作为强约束；必须由确定性代码强制限制迭代次数、时间与成本预算，超限后终止或转人工。",
        reference="手册 4.2 & 13.3 | phase2_langgraph/01_basic_graph_and_loop.py",
    ),
    # --- fsm ---
    Question(
        qid="FSM-01",
        topic="fsm",
        qtype="single",
        prompt="在任务状态机中，`attempts < max_attempts` 决定 `RUNNING` 遇到暂时失败时能否进入 `RETRY_WAIT`，它属于哪个概念？",
        options={
            "A": "Terminal State",
            "B": "Guard（前置条件/守卫）",
            "C": "Reducer",
            "D": "Fencing Token",
        },
        answer=frozenset({"B"}),
        explanation="Guard 用于限制某条状态转换边是否允许触发，防止重试耗尽后继续进入 RETRY_WAIT。",
        reference="手册 3.2 | phase1_runtime/state_machine.py",
    ),
    Question(
        qid="FSM-02",
        topic="fsm",
        qtype="single",
        prompt="两个 Worker 同时领取同一个 QUEUED 任务，以下哪条 SQL 能真正防止重复领取？",
        options={
            "A": "`UPDATE tasks SET status='RUNNING' WHERE id='task-001'`",
            "B": "先 `SELECT status` 再在应用层判断后 `UPDATE tasks SET status='RUNNING' WHERE id='task-001'`",
            "C": "`UPDATE tasks SET status='RUNNING', version=version+1 WHERE id='task-001' AND status='QUEUED' AND version=3`",
            "D": "`INSERT INTO logs VALUES ('claimed')`",
        },
        answer=frozenset({"C"}),
        explanation="无条件 UPDATE 或非原子的“先查后写”无法阻止并发竞态，需要依赖数据库行级原子 CAS 条件更新。",
        reference="手册 3.4 | phase1_runtime/task_queue.py",
    ),
    Question(
        qid="FSM-03",
        topic="fsm",
        qtype="single",
        prompt="旧 Worker 遭遇长时间 GC 停顿导致租约（Lease）过期，新 Worker 已接管任务。防止旧 Worker 苏醒后覆盖任务状态的关键机制是？",
        options={
            "A": "Fencing Token（单调递增令牌，写入时校验）",
            "B": "把超时时间改成 0",
            "C": "增大日志级别",
            "D": "仅在旧 Worker 内存里设一个布尔变量",
        },
        answer=frozenset({"A"}),
        explanation="每次成功领取单调递增 fencing_token，状态回写时必须带上 `AND fencing_token = ?`，旧 Worker 的过时写入会被数据库拒绝。",
        reference="手册 3.4 | phase1_runtime/task_queue.py",
    ),
    Question(
        qid="FSM-04",
        topic="fsm",
        qtype="single",
        prompt="为了保证“业务状态更新”和“待发送事件发布”之间的一致性，避免数据库提交成功但消息发送失败，应采用什么模式？",
        options={
            "A": "Transactional Outbox（与业务写入同事务写 Outbox 表，再异步投递）",
            "B": "先发消息，再祈祷数据库一定成功",
            "C": "只写内存 Queue",
            "D": "关闭数据库事务",
        },
        answer=frozenset({"A"}),
        explanation="Transactional Outbox 把业务记录和待发事件放在同一个数据库事务内提交，之后由投递器可靠发布。",
        reference="手册 3.4 | phase1_runtime/idempotency.py",
    ),
    Question(
        qid="FSM-05",
        topic="fsm",
        qtype="single",
        prompt="关于 DAG、State Machine、Agent Graph 的区别，以下说法最准确的是？",
        options={
            "A": "三者严格互斥，同一系统只能选一种",
            "B": "DAG 无环；State Machine 建模事件驱动的状态转换；Agent Graph 支持循环与动态路由，且三者可以组合",
            "C": "Agent Graph 不能有条件分支",
            "D": "DAG 专门用于无限循环推理",
        },
        answer=frozenset({"B"}),
        explanation="DAG 用于固定流水线，State Machine 管理任务生命周期，Agent Graph 支持推理/工具循环，实际系统中常组合使用。",
        reference="手册 3.5",
    ),
    # --- langgraph ---
    Question(
        qid="LG-01",
        topic="langgraph",
        qtype="single",
        prompt="在 LangGraph 中，两个并行节点在同一 Superstep 同时向 `logs` 字段返回新列表元素，如果未定义 Reducer，最可能发生什么？",
        options={
            "A": "自动按节点字母序拼接列表",
            "B": "触发并发状态更新冲突（缺少合并规则）",
            "C": "自动把列表去重并排序",
            "D": "自动转为 SQLite 表",
        },
        answer=frozenset({"B"}),
        explanation="普通字段缺少合并规则时，多个并行节点同时写入会冲突；应使用 `Annotated[list[str], operator.add]` 等 Reducer。",
        reference="手册 4.3 | phase2_langgraph/02_reducer_and_superstep.py",
    ),
    Question(
        qid="LG-02",
        topic="langgraph",
        qtype="single",
        prompt="LangGraph 中用于根据运行时状态动态分发多个并行分支（dynamic fan-out）的机制是？",
        options={
            "A": "`Send`",
            "B": "`Enum`",
            "C": "`RetryPolicy`",
            "D": "`Query`",
        },
        answer=frozenset({"A"}),
        explanation="`Send(node_name, payload)` 可以在 conditional_edges 中按运行时任务列表动态 fan-out。",
        reference="手册 4.1 | phase2_langgraph/02_reducer_and_superstep.py",
    ),
    Question(
        qid="LG-03",
        topic="langgraph",
        qtype="single",
        prompt="【手册原题 Q4】LangGraph `interrupt` 恢复时，从哪里继续执行？",
        options={
            "A": "从被中断节点开头重新执行",
            "B": "恢复 Python 内存调用栈",
            "C": "总是从 START 开始整个 Graph",
        },
        answer=frozenset({"A"}),
        explanation="`interrupt` 并未保存 Python 函数调用栈；恢复时会从被中断节点开头重新执行，因此 `interrupt()` 之前绝不能放非幂等外部副作用。",
        reference="手册 5.8 & 14 Q4 | phase2_langgraph/04_interrupt_and_hitl.py",
    ),
    Question(
        qid="LG-04",
        topic="langgraph",
        qtype="tf",
        prompt="判断：在 LangGraph 的审批节点里，先调用 `send_email()` 通知主管，再调用 `interrupt('是否批准？')` 是安全的最佳实践。",
        options={"T": "正确", "F": "错误"},
        answer=frozenset({"F"}),
        explanation="恢复时节点从头重跑，`send_email()` 会被执行两次！应拆成独立节点并做幂等保护。",
        reference="手册 5.8 | phase2_langgraph/04_interrupt_and_hitl.py",
    ),
    Question(
        qid="LG-05",
        topic="langgraph",
        qtype="single",
        prompt="LangGraph 借鉴 Pregel 模型按离散 Superstep 推进，Superstep 不直接决定以下哪一项？",
        options={
            "A": "并行执行粒度",
            "B": "状态更新可见性边界",
            "C": "Checkpoint 边界与恢复粒度",
            "D": "LLM 模型权重参数",
        },
        answer=frozenset({"D"}),
        explanation="Superstep 决定并行调度、状态合并可见性以及 Checkpoint/恢复边界，与模型权重无关。",
        reference="手册 4.4",
    ),
    # --- checkpoint ---
    Question(
        qid="CP-01",
        topic="checkpoint",
        qtype="single",
        prompt="【手册原题 Q1】Checkpoint 与聊天历史有什么区别？",
        options={
            "A": "只保存 Prompt",
            "B": "保存可恢复的执行状态（含状态值、下一执行位置等）",
            "C": "只保存模型参数",
        },
        answer=frozenset({"B"}),
        explanation="Checkpoint 是某一个可恢复执行位置及关联状态的持久化记录，对话消息只是其中一种可能字段。",
        reference="手册 5.1 & 14 Q1 | phase1_runtime/checkpoint.py",
    ),
    Question(
        qid="CP-02",
        topic="checkpoint",
        qtype="single",
        prompt="同一个 `thread_id` 下，如果上次图执行因报错中断，想要继续未完成的工作（而非从头提交新输入），应调用？",
        options={
            "A": "`graph.invoke(initial_input, config)`",
            "B": "`graph.invoke(None, config)`",
            "C": "`graph.get_state(config)`",
            "D": "`graph.compile()`",
        },
        answer=frozenset({"B"}),
        explanation="传入 `None` 表示延续当前 thread_id 未完成的工作；传入新 input 会提交新输入；`Command(resume=...)` 用于恢复人工中断。",
        reference="手册 5.4 | phase2_langgraph/03_checkpoint_and_history.py",
    ),
    Question(
        qid="CP-03",
        topic="checkpoint",
        qtype="single",
        prompt="对比 Checkpoint 的三种 Durability 模式（`sync` / `async` / `exit`），哪种在每一步开始前同步落盘、恢复能力最强但延迟更高？",
        options={
            "A": "`exit`",
            "B": "`async`",
            "C": "`sync`",
            "D": "`MemorySaver`",
        },
        answer=frozenset({"C"}),
        explanation="`sync` 在下一步开始前同步写入存储；`async` 后台写入可能丢最近一步；`exit` 退出时写入，中途崩溃可能丢进度。",
        reference="手册 5.5",
    ),
    Question(
        qid="CP-04",
        topic="checkpoint",
        qtype="tf",
        prompt="判断：从旧 Checkpoint 执行 Time-Travel 重放时，外部系统（例如已发出的邮件、已写入的数据库）会自动回滚。",
        options={"T": "正确", "F": "错误"},
        answer=frozenset({"F"}),
        explanation="重放不会撤销外部世界已发生的动作，反而可能再次执行其后的节点与外部调用，必须做好幂等保护。",
        reference="手册 5.4 | phase2_langgraph/03_checkpoint_and_history.py",
    ),
    Question(
        qid="CP-05",
        topic="checkpoint",
        qtype="single",
        prompt="在并行 Superstep 中，如果节点 A 成功而节点 B 失败，LangGraph 避免节点 A 被重复计算所依赖的持久化机制是？",
        options={
            "A": "Pending Writes（保存本轮已成功节点的中间写入）",
            "B": "删除整个数据库重跑",
            "C": "仅保留 stdout 日志",
            "D": "把 A 放进 Vector DB",
        },
        answer=frozenset({"A"}),
        explanation="Pending Writes 持久化了同一 Superstep 内已完成节点的输出，恢复时不必再次计算 A。",
        reference="手册 5.3 | phase1_runtime/checkpoint.py",
    ),
    # --- temporal ---
    Question(
        qid="TMP-01",
        topic="temporal",
        qtype="single",
        prompt="【手册原题 Q2】为什么不能在 Temporal Workflow 中直接调用 LLM？",
        options={
            "A": "Temporal 不支持 Python",
            "B": "LLM 调用非确定性，可能破坏基于 Event History 的确定性重放（Replay）",
            "C": "Workflow 不允许参数",
        },
        answer=frozenset({"B"}),
        explanation="Workflow 编排逻辑必须确定性兼容历史重放；LLM、外部 API、DB、普通随机数与实时钟都应放进 Activity 或使用 SDK 确定性接口。",
        reference="手册 6.6 & 14 Q2 | phase3_temporal/replay_simulator.py",
    ),
    Question(
        qid="TMP-02",
        topic="temporal",
        qtype="single",
        prompt="Temporal Worker 崩溃后，新 Worker 接收 Event History 并执行 Replay。对于历史中已记录 `ActivityTaskCompleted` 的 Activity，会发生什么？",
        options={
            "A": "会被再执行一次以校验一致性",
            "B": "直接复用历史中记录的结果，不会再次执行该 Activity",
            "C": "直接丢弃结果并抛出 Timeout",
            "D": "永久阻塞等待人工介入",
        },
        answer=frozenset({"B"}),
        explanation="Replay 仅重跑 Workflow 编排逻辑以重建状态，不会重复执行已有完成事件的 Activity。",
        reference="手册 6.5 | phase3_temporal/replay_simulator.py",
    ),
    Question(
        qid="TMP-03",
        topic="temporal",
        qtype="single",
        prompt="在 Temporal 中，调用方既想向运行中的 Workflow 提交审批决定，又想同步拿到“当前是否允许提交/校验结果”，最合适使用哪种消息机制？",
        options={
            "A": "`Query`（只读）",
            "B": "`Signal`（异步无返回值）",
            "C": "`Update`（可变状态并同步返回结果）",
            "D": "`Timer`",
        },
        answer=frozenset({"C"}),
        explanation="`Query` 只读状态，`Signal` 异步发送无返回值，`Update` 支持校验修改并把结果同步返回调用方。",
        reference="手册 6.3 | phase3_temporal/workflows.py",
    ),
    Question(
        qid="TMP-04",
        topic="temporal",
        qtype="single",
        prompt="在 Temporal Activity 超时层次中，表示“单次尝试执行时长上限”的超时是？",
        options={
            "A": "`Schedule-to-Start`",
            "B": "`Start-to-Close`",
            "C": "`Schedule-to-Close`",
            "D": "`Heartbeat Timeout`",
        },
        answer=frozenset({"B"}),
        explanation="`Schedule-to-Start` 限排队时长，`Start-to-Close` 限单次尝试时长，`Schedule-to-Close` 限含重试的总时长，`Heartbeat` 检测长任务无响应。",
        reference="手册 8.3 | phase3_temporal/workflows.py",
    ),
    Question(
        qid="TMP-05",
        topic="temporal",
        qtype="single",
        prompt="【手册原题 Q5】持续两个月的学习计划，每天需要调度任务并等待人工输入，哪个更适合外层编排？",
        options={
            "A": "单次 HTTP 请求",
            "B": "Temporal Workflow",
            "C": "Python 内存 while 循环",
        },
        answer=frozenset({"B"}),
        explanation="Temporal 擅长跨天/跨月长周期定时、持久化等待外部 Signal 与故障恢复，且等待期间不占业务 Worker 计算资源。",
        reference="手册 6.1 & 14 Q5 | phase3_temporal/workflows.py",
    ),
    # --- reliability ---
    Question(
        qid="REL-01",
        topic="reliability",
        qtype="single",
        prompt="【手册原题 Q3】外部系统已写入成功，但 Worker 在向 Runtime 报告完成前崩溃，怎么办？",
        options={
            "A": "仅依赖 Checkpoint 保证不重复",
            "B": "直接无限重试",
            "C": "使用稳定幂等键，必要时查询实际结果",
        },
        answer=frozenset({"C"}),
        explanation="外部副作用成功与 Runtime 确认不是原子事务，Activity 属于 at-least-once 语义，必须通过稳定幂等键与结果查询保证不重复。",
        reference="手册 8.1 & 14 Q3 | phase1_runtime/idempotency.py",
    ),
    Question(
        qid="REL-02",
        topic="reliability",
        qtype="tf",
        prompt="判断：Activity 发生 `Start-to-Close` 超时后，旧 Worker 上正在运行的函数代码一定已经被立刻终止。",
        options={"T": "正确", "F": "错误"},
        answer=frozenset({"F"}),
        explanation="超时只代表协调者认为此次尝试失效并可能调度重试，旧 Worker 线程可能仍在跑，新旧尝试可能重叠，仍需幂等、租约与取消处理。",
        reference="手册 8.3 | phase1_runtime/retry.py",
    ),
    Question(
        qid="REL-03",
        topic="reliability",
        qtype="multi",
        prompt="多选：关于跨服务 Saga 补偿模式，以下说法正确的有？",
        options={
            "A": "补偿是独立的业务操作，不是数据库自动回滚",
            "B": "补偿操作自身也可能失败，应设计为可重试且尽量幂等",
            "C": "先判断未知结果（是否真的成功），再决定重试还是补偿",
            "D": "不可逆操作应优先放到最后或先经过人工审批",
        },
        answer=frozenset({"A", "B", "C", "D"}),
        explanation="四条均为 Saga 落地的核心原则：业务补偿、可重试幂等、未知结果优先核查、不可逆操作后置或审批。",
        reference="手册 8.4 | phase3_temporal/saga_example.py",
    ),
    Question(
        qid="REL-04",
        topic="reliability",
        qtype="single",
        prompt="指数退避公式为 `delay_n = min(cap, base * factor^(n-1))`。当 `base=1s, factor=2, cap=30s` 时，第 6 次重试等待及前 6 次累计等待分别是？",
        options={
            "A": "32s，累计 63s",
            "B": "30s，累计 61s",
            "C": "16s，累计 31s",
            "D": "30s，累计 90s",
        },
        answer=frozenset({"B"}),
        explanation="1 + 2 + 4 + 8 + 16 + min(30, 32)=30 -> 累计 61 秒（未加 Jitter）。",
        reference="手册 8.2 | phase1_runtime/retry.py",
    ),
    Question(
        qid="REL-05",
        topic="reliability",
        qtype="single",
        prompt="在 `Temporal + LangGraph` 混合架构中，哪一种职责切分最合理？",
        options={
            "A": "让 LangGraph 做分布式定时调度器，Temporal 只存 Prompt",
            "B": "Temporal 负责端到端长周期业务生命周期/审批/定时，LangGraph 负责单次可控 AI 分析反思闭环，并分清两者与业务 DB 的数据所有权",
            "C": "把所有仓库源码、向量索引和业务订单全部塞进 LangGraph Checkpoint",
            "D": "只要是 2 秒钟的普通问答 API，也必须部署 Temporal 集群",
        },
        answer=frozenset({"B"}),
        explanation="短任务无需过度设计引入 Temporal；长周期复杂编排时，Temporal 管外层可靠流程，LangGraph 管内层 AI 图推理，大产物放对象存储、检索放向量库。",
        reference="手册 5.6 & 10.1–10.3",
    ),
)


# 对应手册 15.2：复习时必须回答的 10 个工程问题
REVIEW_QUESTIONS: tuple[ReviewQuestion, ...] = (
    ReviewQuestion(
        rid="RV-01",
        topic="checkpoint",
        prompt="Worker 被杀死后，任务状态在哪里？如何恢复？",
        key_points=(
            "状态在持久化存储（如 PostgreSQL/SQLite Checkpoint 表或 Temporal Persistence），不在 Worker 内存",
            "Lease 过期/调度器感知后由新 Worker 通过 CAS 领取任务",
            "读取最新 Checkpoint（或 Replay Event History），跳过已完成步骤继续推进",
        ),
        reference="手册 5.2 & 15.2 | phase1_runtime/mini_engine.py",
    ),
    ReviewQuestion(
        rid="RV-02",
        topic="checkpoint",
        prompt="已完成的节点或 Activity 哪些会被重跑，哪些不会？",
        key_points=(
            "已同步提交 Checkpoint 或 Event History 已记录 Completed 的步骤不会重跑",
            "崩溃时未确认完成的步骤可能会重跑（at-least-once）",
            "LangGraph interrupt 所在节点恢复时会从节点开头重跑；Time-Travel 重放会重跑快照之后的节点",
        ),
        reference="手册 5.2, 5.8, 6.5",
    ),
    ReviewQuestion(
        rid="RV-03",
        topic="checkpoint",
        prompt="Checkpoint 的同步（sync）与异步（async）模式有什么取舍？",
        key_points=(
            "sync 在下一步开始前同步落盘，恢复保证最强，但增加每步写入延迟",
            "async 后台异步写入，吞吐与延迟更优，但进程崩溃可能丢失最近未落盘写入",
            "exit 仅退出时落盘，写入最少，但中途崩溃可能丢失本次执行全部进度",
        ),
        reference="手册 5.5",
    ),
    ReviewQuestion(
        rid="RV-04",
        topic="reliability",
        prompt="怎样判断某个任务已经产生外部业务副作用？",
        key_points=(
            "仅看 Runtime 本地状态或超时报错无法判定，未确认应视为“结果未知”而非失败",
            "依赖稳定幂等键（idempotency_key）、业务唯一标识或向外部系统查询实际结果",
            "区分可查证外部系统与不可逆动作，避免盲目重复提交",
        ),
        reference="手册 8.1",
    ),
    ReviewQuestion(
        rid="RV-05",
        topic="fsm",
        prompt="两个 Worker 同时执行同一任务，如何避免重复写入？",
        key_points=(
            "领取阶段用原子 CAS（`status='QUEUED' AND version=?`）防止双领",
            "运行与状态回写阶段结合 Lease + Heartbeat + 单调递增 Fencing Token",
            "业务落库最终仍需靠数据库 UNIQUE 幂等键防重叠重试写入",
        ),
        reference="手册 3.4 & 8.1 | phase1_runtime/task_queue.py",
    ),
    ReviewQuestion(
        rid="RV-06",
        topic="temporal",
        prompt="Timeout 之后旧 Worker 是否一定停止？",
        key_points=(
            "不一定；超时只是协调方停止等待并可能触发新尝试",
            "新旧尝试可能短暂重叠执行",
            "需要协作式取消（cancellation）、租约/Fencing Token 与幂等保护",
        ),
        reference="手册 8.3 | phase1_runtime/retry.py",
    ),
    ReviewQuestion(
        rid="RV-07",
        topic="langgraph",
        prompt="审批等待期间外部状态变化，如何重新校验？",
        key_points=(
            "审批可能等待数小时/数天，外部业务数据、权限或审批有效期可能已变更",
            "审批通过后的执行节点应先读取最新业务状态并做前置 Guard/权限校验",
            "校验通过后再执行幂等业务写入，否则拒绝或转人工",
        ),
        reference="手册 5.8 & 7.3",
    ),
    ReviewQuestion(
        rid="RV-08",
        topic="temporal",
        prompt="为什么 Temporal Workflow 需要确定性？代码升级如何保护旧历史？",
        key_points=(
            "Temporal 通过 Replay 重放编排代码并比对历史事件来重建内存状态",
            "非确定性操作（LLM/随机/实时钟/直接 IO）会导致命令序列与历史冲突",
            "升级时需通过 SDK 版本管理（Versioning/Patching）与 Replay 测试保护存量未完成任务",
        ),
        reference="手册 6.6 | phase3_temporal/replay_simulator.py",
    ),
    ReviewQuestion(
        rid="RV-09",
        topic="checkpoint",
        prompt="如何平衡 Checkpoint / Event History 大小与恢复成本？",
        key_points=(
            "不要把大体积源码、文件、向量索引直接塞进 Checkpoint，改存对象存储/DB，Checkpoint 只留引用",
            "Temporal 长生命周期任务使用 Continue-As-New 携带必要状态开启新 Run 控制历史长度",
            "按用途拆分 Checkpoint、Memory、Business State 与 Artifact Store",
        ),
        reference="手册 5.6 & 6.3",
    ),
    ReviewQuestion(
        rid="RV-10",
        topic="reliability",
        prompt="怎样区分 Agent 内层执行与业务外层编排的职责？",
        key_points=(
            "内层 Agent Runtime（如 LangGraph）：可控循环、动态工具调用、规划评估反思",
            "外层 Workflow Engine（如 Temporal）：跨天/跨服务业务生命周期、持久化等待审批、定时与重试",
            "集成时需明确谁管人工等待与重试，并用稳定 task_id 区分首次启动与恢复",
        ),
        reference="手册 10.1–10.3",
    ),
)


def filter_questions(topic: str = "all") -> list[Question]:
    if topic == "all":
        return list(QUESTIONS)
    if topic not in TOPICS:
        raise ValueError(f"未知主题 {topic!r}，可选: {['all', *TOPICS.keys()]}")
    return [q for q in QUESTIONS if q.topic == topic]


def parse_answer_input(raw: str, qtype: str) -> frozenset[str]:
    """标准化用户输入答案，例如 'a, c' -> frozenset({'A', 'C'})。"""
    cleaned = raw.strip().upper().replace("，", ",").replace(" ", "")
    if not cleaned:
        return frozenset()
    if qtype == "tf":
        mapping = {"TRUE": "T", "1": "T", "是": "T", "对": "T", "Y": "T", "FALSE": "F", "0": "F", "否": "F", "错": "F", "N": "F"}
        return frozenset({mapping.get(cleaned, cleaned)})
    if "," in cleaned:
        parts = [p for p in cleaned.split(",") if p]
        return frozenset(parts)
    return frozenset(ch for ch in cleaned if ch.isalpha())
