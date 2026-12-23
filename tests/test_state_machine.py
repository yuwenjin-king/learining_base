import pytest

from phase1_runtime.state_machine import (
    Event,
    InvalidTransitionError,
    Status,
    TaskContext,
    TaskStateMachine,
    can_transition,
)


def test_full_happy_path_with_retry_and_approval():
    sm = TaskStateMachine(context=TaskContext(attempts=0, max_attempts=3))
    assert sm.apply(Event.SUBMIT) == Status.QUEUED
    assert sm.apply(Event.CLAIM, context=TaskContext(attempts=1, max_attempts=3)) == Status.RUNNING
    assert sm.apply(Event.TRANSIENT_FAILURE) == Status.RETRY_WAIT
    assert sm.apply(Event.BACKOFF_ELAPSED) == Status.QUEUED
    assert sm.apply(Event.CLAIM, context=TaskContext(attempts=2, max_attempts=3)) == Status.RUNNING
    assert sm.apply(Event.WAIT_FOR_APPROVAL) == Status.WAITING_INPUT
    assert sm.apply(Event.APPROVAL_RECEIVED) == Status.RUNNING
    assert sm.apply(Event.COMPLETE) == Status.SUCCEEDED
    assert sm.is_terminal
    assert len(sm.history) == 8


def test_invalid_transition_raises():
    sm = TaskStateMachine(status=Status.CREATED)
    with pytest.raises(InvalidTransitionError):
        sm.apply(Event.COMPLETE)

    sm_done = TaskStateMachine(status=Status.SUCCEEDED)
    with pytest.raises(InvalidTransitionError):
        sm_done.apply(Event.CLAIM)


def test_retry_guard_blocks_when_attempts_exhausted():
    sm = TaskStateMachine(status=Status.RUNNING, context=TaskContext(attempts=3, max_attempts=3))
    with pytest.raises(InvalidTransitionError):
        sm.apply(Event.TRANSIENT_FAILURE)
    assert sm.apply(Event.RETRY_EXHAUSTED) == Status.FAILED


def test_can_transition_helper():
    assert can_transition(Status.QUEUED, Status.RUNNING)
    assert not can_transition(Status.CREATED, Status.SUCCEEDED)
    assert not can_transition(Status.FAILED, Status.RUNNING)
