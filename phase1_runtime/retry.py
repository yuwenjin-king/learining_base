"""Day 3：指数退避（Exponential Backoff）、Jitter、重试预算与超时封装。

【为什么不能写一个简单的 `for i in range(3): try ... except: pass`？】
在调用 LLM API 或外部微服务时，朴素重试有 4 个经典事故：
1. 立即密集重试（无退避）：把本来已经过载的下游瞬间打崩；
2. 惊群效应（无 Jitter）：1000 个任务同时在 t=0 失败，又同时在 t=1s、2s、4s 一起冲向下游；
3. 对不可重试错误瞎重试：例如 API Key 错误、参数不合法，重试 100 次只会白烧配额和延迟；
4. 无总预算/无单次超时：单次请求卡死 10 分钟或重试累计耗尽 SLA，拖垮整个 Worker 池。

【本文件的核心设计思路】
- 用 `RetryPolicy`（不可变配置）把重试规则与业务函数彻底解耦；
- 指数退避 + Cap 封顶：`delay_n = min(cap, base * factor^(n-1))`（对应手册 8.2）；
- 引入 `jitter_ratio` 在计算出的退避值附近随机抖动，打散并发尖峰；
- 区分 `NonRetryableError`（立刻快速失败）与暂时性故障；
- 支持依赖注入 `sleep_fn` / `clock_fn` / `rng`：这样单元测试不用真的 `time.sleep(30)`，
  可以毫秒级精准验证退避曲线和随机抖动！

运行方式：
    python3 -m phase1_runtime.retry
"""

from __future__ import annotations

import concurrent.futures
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, TypeVar

T = TypeVar("T")


# 为什么单独定义 NonRetryableError？
# 调用方（例如节点逻辑）最清楚某次异常是“网络抖动 503”（值得重试）还是“鉴权/参数错误”（重试必败）。
# 在 mini_engine.py 里，我们甚至还利用 `non_retryable_types` 透传 ApprovalRequired 挂起信号，
# 避免把“正常等待人工审批”误当成失败重试 3 次！
class NonRetryableError(RuntimeError):
    """业务校验失败、鉴权失败等不应重试的错误。"""


class RetryExhaustedError(RuntimeError):
    """达到最大尝试次数或重试总预算耗尽。"""

    def __init__(self, attempts: int, last_error: BaseException):
        # 把 attempts 和 last_error 挂到异常属性上，方便上层记录日志或上报指标，而不必解析报错文案。
        self.attempts = attempts
        self.last_error = last_error
        super().__init__(f"重试耗尽（共尝试 {attempts} 次），最后错误: {last_error}")


# 为什么用 frozen=True？
# 策略对象往往会被多个并发任务共享；冻结后既线程安全，也能在需要微调时用 `dataclasses.replace()`
# 创建局部副本（见 mini_engine.py），不会污染全局配置。
@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 4
    base_delay_s: float = 1.0
    factor: float = 2.0
    max_delay_s: float = 30.0
    jitter_ratio: float = 0.2  # 0.0 表示无抖动；0.2 表示在 [0.8, 1.2] 倍之间抖动
    total_budget_s: Optional[float] = None
    per_attempt_timeout_s: Optional[float] = None
    non_retryable_types: tuple[type[BaseException], ...] = (NonRetryableError,)

    def compute_delay(self, retry_index: int, rng: Optional[random.Random] = None) -> float:
        """计算第 retry_index 次重试（从 1 开始）前的等待时间（秒）。"""
        if retry_index < 1:
            raise ValueError("retry_index 必须 >= 1")
        # 指数增长并用 max_delay_s（cap）封顶：防止重试次数多时等出几小时的荒谬延迟。
        raw = min(self.max_delay_s, self.base_delay_s * (self.factor ** (retry_index - 1)))
        if self.jitter_ratio <= 0:
            return raw
        # 允许传入独立的 random.Random(seed) 实例：
        # 好处是不污染全局 random 状态，且测试结果 100% 可复现。
        chooser = rng if rng is not None else random
        low = 1.0 - self.jitter_ratio
        high = 1.0 + self.jitter_ratio
        return max(0.0, raw * chooser.uniform(low, high))


@dataclass
class RetryRecord:
    attempt: int
    error: str
    sleep_s: float


@dataclass
class RetryResult:
    value: object
    attempts: int
    records: list[RetryRecord] = field(default_factory=list)


def _call_with_timeout(fn: Callable[[int], T], attempt: int, timeout_s: Optional[float]) -> T:
    if timeout_s is None:
        return fn(attempt)
    # 【非常重要】理解 Python 线程超时的残酷真相（对应手册 8.3）：
    # `future.result(timeout=...)` 只会让“等待方”按时抛 TimeoutError 返回，
    # 已经在后台线程里跑起来的 `fn()` 无法被强制杀死！
    # 这就是为什么分布式系统里“Activity 超时后，旧 Worker 可能仍在写入外部数据库”，
    # 所以仍然必须搭配 Fencing Token、租约与幂等键。
    #
    # 另外，finally 里使用 `wait=False` 是为了避免 TimeoutError 后主线程反而被卡死在等待旧线程退出上。
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn, attempt)
    try:
        return future.result(timeout=timeout_s)
    except concurrent.futures.TimeoutError as exc:
        future.cancel()
        raise TimeoutError(f"第 {attempt} 次尝试超过 Start-to-Close 超时 ({timeout_s}s)") from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def execute_with_retry(
    fn: Callable[[int], T],
    policy: RetryPolicy,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,  # 为什么用 monotonic 而不是 time.time？
    # 系统时钟 time.time() 可能因为 NTP 校时向前/向后跳变，导致 elapsed 变成负数或突然暴增；
    # time.monotonic() 单调递增，专门用于测量耗时与超时预算。
    rng: Optional[random.Random] = None,
) -> RetryResult:
    """按策略执行 fn(attempt)，记录每次失败与退避时长。"""
    started = clock_fn()
    records: list[RetryRecord] = []
    last_error: Optional[BaseException] = None

    for attempt in range(1, policy.max_attempts + 1):
        try:
            value = _call_with_timeout(fn, attempt, policy.per_attempt_timeout_s)
            return RetryResult(value=value, attempts=attempt, records=records)
        except policy.non_retryable_types:
            # 命中不可重试异常类型：直接原样抛出，保留最原始的异常栈与类型。
            raise
        except Exception as exc:  # noqa: BLE001
            # 为什么捕获 Exception 而不是 BaseException？
            # 不吞掉 KeyboardInterrupt / SystemExit 等进程级中断信号。
            last_error = exc
            if attempt >= policy.max_attempts:
                break

            delay = policy.compute_delay(attempt, rng=rng)
            if policy.total_budget_s is not None:
                elapsed = clock_fn() - started
                remaining = policy.total_budget_s - elapsed
                # 如果剩余总预算连“等待本次退避”都不够了，直接放弃重试，
                # 没必要白白睡到超时才失败（对应 Temporal 的 Schedule-to-Close 概念）。
                if remaining <= 0 or delay > remaining:
                    records.append(RetryRecord(attempt=attempt, error=str(exc), sleep_s=0.0))
                    raise RetryExhaustedError(attempt, exc) from exc

            records.append(RetryRecord(attempt=attempt, error=str(exc), sleep_s=delay))
            sleep_fn(delay)

    assert last_error is not None
    raise RetryExhaustedError(policy.max_attempts, last_error) from last_error


def _demo() -> None:
    print("=== 1. 手册 8.2 退避表（base=1, factor=2, cap=30, 无 jitter）===")
    table_policy = RetryPolicy(base_delay_s=1.0, factor=2.0, max_delay_s=30.0, jitter_ratio=0.0)
    total = 0.0
    for i in range(1, 7):
        d = table_policy.compute_delay(i)
        total += d
        print(f"  第 {i} 次重试等待: {d:5.1f}s")
    print(f"  累计等待: {total:.1f}s")

    print("\n=== 2. 模拟前 2 次暂时失败，第 3 次成功（带 Jitter）===")
    def flaky_llm(attempt: int) -> str:
        if attempt < 3:
            raise RuntimeError(f"LLM 503 Temporary Unavailable (attempt={attempt})")
        return f"plan-generated-on-attempt-{attempt}"

    policy = RetryPolicy(max_attempts=4, base_delay_s=0.05, factor=2.0, max_delay_s=0.5, jitter_ratio=0.2)
    result = execute_with_retry(flaky_llm, policy, rng=random.Random(42))
    print(f"  成功结果: {result.value} (attempts={result.attempts})")
    for r in result.records:
        print(f"    重试记录: attempt={r.attempt}, sleep={r.sleep_s:.4f}s, err={r.error}")

    print("\n=== 3. NonRetryableError 快速失败 ===")
    try:
        execute_with_retry(lambda _: (_ for _ in ()).throw(NonRetryableError("API Key 无效")), policy)
    except NonRetryableError as exc:
        print(f"  [未重试直接抛出] {exc}")


if __name__ == "__main__":
    _demo()
