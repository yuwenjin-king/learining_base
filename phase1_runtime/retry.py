"""Day 3：指数退避（Exponential Backoff）、Jitter、重试预算与超时封装。

对应手册 8.2：
    delay_n = min(cap, base * factor^(n-1))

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


class NonRetryableError(RuntimeError):
    """业务校验失败、鉴权失败等不应重试的错误。"""


class RetryExhaustedError(RuntimeError):
    """达到最大尝试次数或重试总预算耗尽。"""

    def __init__(self, attempts: int, last_error: BaseException):
        self.attempts = attempts
        self.last_error = last_error
        super().__init__(f"重试耗尽（共尝试 {attempts} 次），最后错误: {last_error}")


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
        raw = min(self.max_delay_s, self.base_delay_s * (self.factor ** (retry_index - 1)))
        if self.jitter_ratio <= 0:
            return raw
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
    # 教学示例：超时只能停止当前调用方等待，并不能强制杀掉仍在运行的线程（手册 8.3）！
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
    clock_fn: Callable[[], float] = time.monotonic,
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
            raise
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt >= policy.max_attempts:
                break

            delay = policy.compute_delay(attempt, rng=rng)
            if policy.total_budget_s is not None:
                elapsed = clock_fn() - started
                remaining = policy.total_budget_s - elapsed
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
