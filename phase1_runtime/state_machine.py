"""Day 1：任务有限状态机（Finite State Machine）。

演示内容：
1. 状态枚举 Status 与事件枚举 Event；
2. 合法状态转换表与前置条件 Guard（例如 retry 次数上限）；
3. 不可变转换记录 TransitionRecord；
4. 非法转换快速失败（InvalidTransitionError）。

运行方式：
    python3 -m phase1_runtime.state_machine
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Callable, Optional


class Status(str, Enum):
    CREATED = "CREATED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    WAITING_INPUT = "WAITING_INPUT"
    RETRY_WAIT = "RETRY_WAIT"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


TERMINAL_STATES: frozenset[Status] = frozenset(
    {Status.SUCCEEDED, Status.FAILED, Status.CANCELLED}
)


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


class InvalidTransitionError(ValueError):
    """非法状态转换或 Guard 条件未满足时抛出。"""


@dataclass(frozen=True)
class TaskContext:
    attempts: int = 0
    max_attempts: int = 3
    last_error: Optional[str] = None


Guard = Callable[[TaskContext], bool]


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
}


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
        ctx = context if context is not None else self.context
        rule = TRANSITION_TABLE.get((self.status, event))
        if rule is None:
            raise InvalidTransitionError(
                f"非法状态转换: status={self.status.value}, event={event.value}"
            )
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
    """判断两个状态之间是否存在至少一条合法事件边（对应手册 3.3 简版）。"""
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
