"""Day 1：任务有限状态机（Finite State Machine）。

【为什么需要这个文件？】
新手写任务系统时，最常见的写法是用字符串随意改状态，例如：
    task.status = "RUNNING"
    task.status = "SUCCEEDED"
这在业务变复杂后会引发灾难：
- 已取消（CANCELLED）或已失败（FAILED）的任务，被延迟到达的消息重新改回 RUNNING；
- 重试次数早已耗尽（attempts == max_attempts），却因为漏判条件继续进入 RETRY_WAIT 形成死循环；
- 出了线上事故后，不知道状态是怎么一步步跳成这样的。

【本文件的核心设计思路】
把状态转换收口为 `s_{t+1} = δ(s_t, e_t)`（对应手册 3.1）：
1. 所有合法状态和事件用枚举固化（禁止拼写错误）；
2. 用一张显式的 `TRANSITION_TABLE` 声明“当前状态 + 触发事件 -> 目标状态 + 前置 Guard”；
3. 任何未出现在表里的组合、或 Guard 不通过的请求，立即抛出 `InvalidTransitionError`（Fail Fast）；
4. 每次合法转换都会追加一条不可变的 `TransitionRecord`，方便审计与排障。

【注意边界】
这里故意只做“纯内存的状态规则校验”，不包含 SQLite、分布式锁或消息去重。
因为分层解耦后，状态机规则本身可以 100% 脱离数据库做单元测试；
持久化与并发控制交给下一天的 `task_queue.py` 去负责。

运行方式：
    python3 -m phase1_runtime.state_machine
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Callable, Optional


# 为什么同时继承 `str` 和 `Enum`？
# - 继承 Enum：获得枚举安全性（Status.RUNNING），IDE 可补全、可做集合对比；
# - 继承 str：Status.RUNNING.value 本身就是字符串，且序列化到 JSON / 写入 SQLite / 打印日志更自然，
#   不必到处写繁琐的类型转换代码。
class Status(str, Enum):
    CREATED = "CREATED"              # 任务刚创建，尚未入队等待调度
    QUEUED = "QUEUED"                # 已在队列中，等待任意 Worker 领取
    RUNNING = "RUNNING"              # 已被某个 Worker 领取并持有租约执行中
    WAITING_INPUT = "WAITING_INPUT"  # 等待人工审批（此时会释放 Worker，不空占线程）
    RETRY_WAIT = "RETRY_WAIT"        # 遭遇暂时性故障，等待指数退避计时结束
    SUCCEEDED = "SUCCEEDED"          # 终态：成功完成
    FAILED = "FAILED"                # 终态：不可恢复失败或重试耗尽
    CANCELLED = "CANCELLED"          # 终态：已被取消


# 用 frozenset（不可变集合）显式声明终态：
# 终态一旦到达就不能再出发到任何状态，因此它们不会作为 `src` 出现在 TRANSITION_TABLE 中。
# 使用 frozenset 是为了防止运行期代码误调用 `.add()` 修改规则常量。
TERMINAL_STATES: frozenset[Status] = frozenset(
    {Status.SUCCEEDED, Status.FAILED, Status.CANCELLED}
)


# 为什么不直接写 `transition(current, target)`，而要额外引入 Event 枚举？
# 因为“从同一个状态出发，导致去向不同的往往是事件而不是意图”。
# 例如同样是从 RUNNING -> FAILED：
#   - 可能是 FATAL_FAILURE（鉴权失败，立刻放弃，不管还剩几次重试）；
#   - 也可能是 RETRY_EXHAUSTED（暂时故障重试耗尽，要求 Guard 确认 attempts >= max_attempts）。
# 用 (Status, Event) 作为键，可以精确表达不同业务的 Guard 与审计语义。
class Event(str, Enum):
    SUBMIT = "SUBMIT"
    CLAIM = "CLAIM"
    TRANSIENT_FAILURE = "TRANSIENT_FAILURE"
    BACKOFF_ELAPSED = "BACKOFF_ELAPSED"
    RETRY_EXHAUSTED = "RETRY_EXHAUSTED"
    WAIT_FOR_APPROVAL = "WAIT_FOR_APPROVAL"
    APPROVAL_RECEIVED = "APPROVAL_RECEIVED"
    COMPLETE = "COMPLETE"
    FATAL_FAILURE = "FATAL_FAILURE"
    CANCEL = "CANCEL"


# 为什么单独定义 InvalidTransitionError，而不是直接 raise ValueError？
# 继承 ValueError 既兼容上层只捕获 ValueError 的调用方，
# 又让引擎/API 层可以精准区分“状态机非法转换（业务冲突，例如返回 HTTP 409）”和普通参数错误。
class InvalidTransitionError(ValueError):
    """非法状态转换或 Guard 条件未满足时抛出。"""


# frozen=True 让上下文快照不可变：
# Guard 只应“读取并判断”上下文，而不应在校验途中悄悄修改 attempts 等字段。
@dataclass(frozen=True)
class TaskContext:
    attempts: int = 0
    max_attempts: int = 3
    last_error: Optional[str] = None


Guard = Callable[[TaskContext], bool]


# 一条转换规则包含：目标状态 + 可选前置条件 Guard + 拒绝原因说明。
# 把规则数据化（表驱动）而不是写成几十行 if/elif，好处是：
# 1. 一眼看清所有合法路径，方便对照状态图评审；
# 2. 新增状态（例如 PAUSED）时只需改这张表，不易漏掉分支；
# 3. 方便直接用程序扫描/检查死胡同状态或导出文档。
@dataclass(frozen=True)
class TransitionRule:
    target: Status
    guard: Optional[Guard] = None
    reason: str = ""


TRANSITION_TABLE: dict[tuple[Status, Event], TransitionRule] = {
    (Status.CREATED, Event.SUBMIT): TransitionRule(Status.QUEUED),
    (Status.CREATED, Event.CANCEL): TransitionRule(Status.CANCELLED),
    (Status.QUEUED, Event.CLAIM): TransitionRule(Status.RUNNING),
    (Status.QUEUED, Event.CANCEL): TransitionRule(Status.CANCELLED),
    (Status.RUNNING, Event.WAIT_FOR_APPROVAL): TransitionRule(Status.WAITING_INPUT),
    # 关键设计：同样是暂时失败，能否退避重试取决于 attempts < max_attempts。
    # 这样即使上层调度逻辑不小心发错了事件，状态机也会兜底拦截无限重试。
    (Status.RUNNING, Event.TRANSIENT_FAILURE): TransitionRule(
        Status.RETRY_WAIT,
        guard=lambda ctx: ctx.attempts < ctx.max_attempts,
        reason="attempts 必须小于 max_attempts 才能进入 RETRY_WAIT",
    ),
    (Status.RUNNING, Event.RETRY_EXHAUSTED): TransitionRule(
        Status.FAILED,
        guard=lambda ctx: ctx.attempts >= ctx.max_attempts,
        reason="attempts 未达到 max_attempts，不应直接判定重试耗尽",
    ),
    (Status.RUNNING, Event.COMPLETE): TransitionRule(Status.SUCCEEDED),
    (Status.RUNNING, Event.FATAL_FAILURE): TransitionRule(Status.FAILED),
    (Status.RUNNING, Event.CANCEL): TransitionRule(Status.CANCELLED),
    (Status.WAITING_INPUT, Event.APPROVAL_RECEIVED): TransitionRule(Status.RUNNING),
    (Status.WAITING_INPUT, Event.CANCEL): TransitionRule(Status.CANCELLED),
    (Status.RETRY_WAIT, Event.BACKOFF_ELAPSED): TransitionRule(Status.QUEUED),
    (Status.RETRY_WAIT, Event.RETRY_EXHAUSTED): TransitionRule(
        Status.FAILED,
        guard=lambda ctx: ctx.attempts >= ctx.max_attempts,
        reason="attempts 未达到 max_attempts，不应判定重试耗尽",
    ),
    (Status.RETRY_WAIT, Event.CANCEL): TransitionRule(Status.CANCELLED),
    # 注意：SUCCEEDED / FAILED / CANCELLED 故意没有出现在这里的键中，
    # 因此对终态施加任何事件都会在查表阶段直接被拒绝。
}


# 记录不可变的审计轨迹：为什么用 UTC ISO 时间戳？
# 分布式系统中不同 Worker 可能位于不同时区，统一用 timezone.utc 才能正确对齐事件先后顺序。
@dataclass(frozen=True)
class TransitionRecord:
    from_status: Status
    event: Event
    to_status: Status
    timestamp: str
    note: str = ""


@dataclass
class TaskStateMachine:
    """进程内任务状态机（不包含持久化、去重与分布式锁）。"""

    status: Status = Status.CREATED
    context: TaskContext = field(default_factory=TaskContext)
    # 为什么用 default_factory=list 而不是直接写 `= []`？
    # Python dataclass 禁止可变的默认值，否则所有实例会共享同一个历史列表造成串数据。
    history: list[TransitionRecord] = field(default_factory=list)

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATES

    def apply(
        self,
        event: Event,
        *,
        context: Optional[TaskContext] = None,
        note: str = "",
    ) -> Status:
        # 使用 `*` 强制 context 和 note 作为关键字参数传入，避免调用方把参数顺序写反。
        ctx = context if context is not None else self.context
        rule = TRANSITION_TABLE.get((self.status, event))
        if rule is None:
            raise InvalidTransitionError(
                f"非法状态转换: status={self.status.value}, event={event.value}"
            )
        # 顺序很重要：必须先检查 Guard 通过，再变更 self.status 与追加 history！
        # 如果先改状态再检查失败，对象会停留在“半更新”的脏状态。
        if rule.guard is not None and not rule.guard(ctx):
            raise InvalidTransitionError(
                f"Guard 未通过: status={self.status.value}, event={event.value} "
                f"(attempts={ctx.attempts}, max_attempts={ctx.max_attempts}) - {rule.reason}"
            )

        record = TransitionRecord(
            from_status=self.status,
            event=event,
            to_status=rule.target,
            timestamp=datetime.now(timezone.utc).isoformat(),
            note=note,
        )
        self.status = rule.target
        self.context = ctx
        self.history.append(record)
        return self.status


def can_transition(current: Status, target: Status) -> bool:
    """判断两个状态之间是否存在至少一条合法事件边（对应手册 3.3 简版）。

    注：这里只检查拓扑连通性，不校验运行时 Guard（如 attempts）。
    真正的转换入口仍应调用 `TaskStateMachine.apply()`。
    """
    return any(
        src == current and rule.target == target
        for (src, _), rule in TRANSITION_TABLE.items()
    )


def _demo() -> None:
    print("=== 任务状态机演示 ===")
    sm = TaskStateMachine(context=TaskContext(attempts=0, max_attempts=3))

    sm.apply(Event.SUBMIT, note="API 接收任务")
    sm.apply(Event.CLAIM, context=TaskContext(attempts=1, max_attempts=3), note="worker-1 领取")
    sm.apply(Event.TRANSIENT_FAILURE, note="LLM 429 限流")
    sm.apply(Event.BACKOFF_ELAPSED, note="指数退避结束")
    sm.apply(Event.CLAIM, context=TaskContext(attempts=2, max_attempts=3), note="worker-2 领取")
    sm.apply(Event.WAIT_FOR_APPROVAL, note="等待人工确认学习计划")
    sm.apply(Event.APPROVAL_RECEIVED, note="用户批准")
    sm.apply(Event.COMPLETE, note="学习计划已幂等保存")

    for rec in sm.history:
        print(f"  {rec.from_status.value:13s} --[{rec.event.value}]--> {rec.to_status.value:13s} ({rec.note})")

    print("\n=== 非法转换验证 ===")
    try:
        sm.apply(Event.CLAIM)
    except InvalidTransitionError as exc:
        print(f"  [拦截成功] {exc}")

    sm_guard = TaskStateMachine(status=Status.RUNNING, context=TaskContext(attempts=3, max_attempts=3))
    try:
        sm_guard.apply(Event.TRANSIENT_FAILURE)
    except InvalidTransitionError as exc:
        print(f"  [Guard 拦截] {exc}")


if __name__ == "__main__":
    _demo()
