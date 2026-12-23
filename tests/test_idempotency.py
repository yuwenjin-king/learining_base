from phase1_runtime.idempotency import IdempotentLearningRepository
from phase1_runtime.task_queue import SQLiteTaskQueue


def test_duplicate_enqueue_is_idempotent(tmp_path):
    q = SQLiteTaskQueue(tmp_path / "q.db")
    assert q.enqueue("task-dup", {"repo": "langchain-ai/langgraph"}) is True
    assert q.enqueue("task-dup", {"repo": "langchain-ai/langgraph"}) is False


def test_save_learning_plan_deduplicates_and_writes_single_outbox(tmp_path):
    repo = IdempotentLearningRepository(tmp_path / "biz.db")

    first = repo.save_learning_plan("task-001", "Plan v1")
    second = repo.save_learning_plan("task-001", "Plan v2 on retry")

    assert first.deduplicated is False
    assert second.deduplicated is True
    assert second.record_id == first.record_id
    assert second.plan == "Plan v1"
    assert repo.count_records() == 1

    outbox = repo.list_unpublished_outbox()
    assert len(outbox) == 1
    assert outbox[0]["payload"]["record_id"] == first.record_id
