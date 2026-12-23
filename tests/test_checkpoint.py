from phase1_runtime.checkpoint import SQLiteCheckpointStore


def test_checkpoint_save_load_and_history(tmp_path):
    store = SQLiteCheckpointStore(tmp_path / "cp.db")
    cp0 = store.save_checkpoint("t-1", 0, {"repo": "org/repo"}, ["analyze_repo"])
    cp1 = store.save_checkpoint(
        "t-1",
        1,
        {"repo": "org/repo", "summary": "done"},
        ["extract_knowledge"],
        parent_checkpoint_id=cp0.checkpoint_id,
    )

    latest = store.load_latest("t-1")
    assert latest is not None
    assert latest.checkpoint_id == cp1.checkpoint_id
    assert latest.next_nodes == ["extract_knowledge"]
    assert latest.parent_checkpoint_id == cp0.checkpoint_id

    history = store.list_history("t-1")
    assert [c.step for c in history] == [0, 1]
    assert store.load_by_id(cp0.checkpoint_id).state == {"repo": "org/repo"}


def test_pending_writes_and_events(tmp_path):
    store = SQLiteCheckpointStore(tmp_path / "cp.db")
    store.save_pending_write("t-2", 2, "analyze_code", {"ok": True})
    store.save_pending_write("t-2", 2, "analyze_deps", {"deps": 5})

    writes = store.load_pending_writes("t-2", 2)
    assert writes == {"analyze_code": {"ok": True}, "analyze_deps": {"deps": 5}}

    store.clear_pending_writes("t-2", 2)
    assert store.load_pending_writes("t-2", 2) == {}

    store.append_event("t-2", "STARTED", {"repo": "a/b"})
    store.append_event("t-2", "COMPLETED", {"ok": True})
    events = store.list_events("t-2")
    assert [e.event_type for e in events] == ["STARTED", "COMPLETED"]
