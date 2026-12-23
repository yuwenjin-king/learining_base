import json
import sqlite3

import pytest

from self_test.grader import grade_challenges
from self_test.llm_generator import (
    LLMConfig,
    LLMConfigError,
    LLMResponseError,
    extract_json_object,
    generate_questions,
    validate_and_build_questions,
)
from self_test.question_bank import (
    QUESTIONS,
    REVIEW_QUESTIONS,
    TOPICS,
    filter_questions,
    parse_answer_input,
)
from self_test.quiz_cli import (
    format_batches,
    format_history,
    format_report,
    main as cli_main,
    run_quiz_session,
    run_review_session,
)
from self_test.store import SelfTestStore


def test_question_bank_integrity():
    assert len(QUESTIONS) == 28
    assert len(REVIEW_QUESTIONS) == 10
    seen_ids = set()
    for q in QUESTIONS:
        assert q.qid not in seen_ids
        seen_ids.add(q.qid)
        assert q.topic in TOPICS
        assert q.qtype in {"single", "multi", "tf"}
        assert q.answer and q.answer.issubset(set(q.options.keys()))
        assert q.explanation and q.reference

    for topic in TOPICS:
        assert len(filter_questions(topic)) >= 3


def test_parse_answer_input():
    assert parse_answer_input(" c ", "single") == frozenset({"C"})
    assert parse_answer_input("a, c", "multi") == frozenset({"A", "C"})
    assert parse_answer_input("cad", "multi") == frozenset({"A", "C", "D"})
    assert parse_answer_input("错", "tf") == frozenset({"F"})
    assert parse_answer_input("true", "tf") == frozenset({"T"})


def test_store_wrong_book_and_mastery(tmp_path):
    store = SelfTestStore(tmp_path / "history.db")
    sid = store.start_session("quiz", "fsm", "builtin", 2)
    store.record_attempt("FSM-01", "fsm", frozenset({"A"}), False, session_id=sid, correct_answer=frozenset({"B"}))
    store.record_attempt("FSM-02", "fsm", frozenset({"C"}), True, session_id=sid, correct_answer=frozenset({"C"}))
    store.finish_session(sid, 2, 1)
    assert store.get_wrong_qids() == ["FSM-01"]

    # 重练答对后自动移出错题本
    sid2 = store.start_session("wrong", "fsm", "mixed", 1)
    store.record_attempt("FSM-01", "fsm", frozenset({"B"}), True, session_id=sid2, correct_answer=frozenset({"B"}))
    store.finish_session(sid2, 1, 1)
    assert store.get_wrong_qids() == []

    fsm_stats = next(t for t in store.get_topic_mastery() if t.topic == "fsm")
    assert fsm_stats.attempted_questions == 2
    assert fsm_stats.latest_correct == 2
    assert fsm_stats.total_attempts == 3
    assert fsm_stats.correct_attempts == 2
    assert len(store.list_sessions()) == 2


def test_legacy_db_schema_migration(tmp_path):
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE quiz_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            qid TEXT NOT NULL,
            topic TEXT NOT NULL,
            user_answer TEXT NOT NULL,
            is_correct INTEGER NOT NULL,
            answered_at REAL NOT NULL
        );
        INSERT INTO quiz_attempts (qid, topic, user_answer, is_correct, answered_at)
        VALUES ('RT-01', 'runtime', 'C', 1, 100.0);
        CREATE TABLE review_ratings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rid TEXT NOT NULL,
            topic TEXT NOT NULL,
            score INTEGER NOT NULL,
            rated_at REAL NOT NULL
        );
        """
    )
    conn.close()

    store = SelfTestStore(db_path)
    assert store.total_attempts_count() == 1
    sid = store.start_session("quiz", "runtime", "builtin", 1)
    store.record_attempt("RT-02", "runtime", frozenset({"F"}), True, session_id=sid, prompt_snapshot="demo")
    assert len(store.get_session_attempts(sid)) == 1


def test_llm_json_parsing_and_validation():
    fenced = '好的，以下是题目：\n```json\n' + json.dumps(
        {
            "questions": [
                {
                    "topic": "fsm",
                    "qtype": "single",
                    "prompt": "这是一个全新的状态机并发领取测试题？",
                    "options": {"A": "错误做法", "B": "CAS条件更新", "C": "忽略", "D": "重启"},
                    "answer": ["B"],
                    "explanation": "CAS 保证原子性",
                    "reference": "手册 3.4",
                },
                {
                    # 非法：single 有 2 个答案，应被过滤掉
                    "topic": "fsm",
                    "qtype": "single",
                    "prompt": "非法题目会被过滤掉吗？",
                    "options": {"A": "1", "B": "2"},
                    "answer": ["A", "B"],
                    "explanation": "bad",
                },
                {
                    # 重复题干，应被过滤掉
                    "topic": "fsm",
                    "qtype": "single",
                    "prompt": "已存在题干",
                    "options": {"A": "1", "B": "2"},
                    "answer": ["A"],
                    "explanation": "dup",
                },
            ]
        },
        ensure_ascii=False,
    ) + "\n```"

    obj = extract_json_object(fenced)
    valid = validate_and_build_questions(obj, existing_prompts=["已存在题干"])
    assert len(valid) == 1
    assert valid[0].answer == frozenset({"B"})

    with pytest.raises(LLMResponseError):
        validate_and_build_questions({"questions": []})


def test_llm_refresh_uses_callback_and_preserves_history(tmp_path):
    store = SelfTestStore(tmp_path / "llm.db")

    def fake_caller(_cfg: LLMConfig, _messages: list[dict[str, str]]) -> str:
        return json.dumps(
            {
                "questions": [
                    {
                        "topic": "temporal",
                        "qtype": "single",
                        "prompt": "Workflow 重放时如何处理已经完成的 Activity 事件？",
                        "options": {"A": "再次调用", "B": "复用历史结果", "C": "报错", "D": "跳过整个Workflow"},
                        "answer": ["B"],
                        "explanation": "Event History 保存结果供 Replay 复用",
                        "reference": "手册 6.5",
                    }
                ]
            },
            ensure_ascii=False,
        )

    cfg = LLMConfig(base_url="https://example.invalid/v1", model="test-model", api_key="dummy-key")
    model_name, qs = generate_questions(topic="temporal", count=1, config=cfg, completion_fn=fake_caller)
    assert model_name == "test-model"
    batch1, saved1 = store.save_generated_questions(qs, model=model_name, topic="temporal")
    assert saved1[0].question.qid == "AI-001"

    # 回答错一次，验证历史快照与错题本都包含 AI 生成题
    sid, correct, answered = run_quiz_session(
        saved1,
        store,
        mode="quiz",
        topic="temporal",
        source="generated",
        input_fn=lambda _p: "A",
        print_fn=lambda _s: None,
    )
    assert (correct, answered) == (0, 1)
    assert store.get_wrong_qids() == ["AI-001"]
    assert store.get_question_by_qid("AI-001") is not None

    # 刷新并停用旧批 AI 题：旧记录必须完整保留，且 mastery_rate 不会超过 100%
    _, qs2 = generate_questions(topic="temporal", count=2, mock=True)
    batch2, saved2 = store.save_generated_questions(qs2, model="mock-llm", replace_active=True, topic="temporal")
    assert batch2 != batch1
    assert [s.question.qid for s in saved2] == ["AI-002", "AI-003"]
    assert len(store.list_questions(topic="temporal", source="generated")) == 2

    hist_detail = format_history(store, session_id=sid)
    assert "AI-001" in hist_detail
    assert "Workflow 重放时如何处理已经完成的 Activity 事件？" in hist_detail
    assert "你的答案=A 正确答案=B" in hist_detail
    assert "batch" in format_batches(store)
    for tm in store.get_topic_mastery():
        assert 0.0 <= tm.mastery_rate <= 1.0


def test_missing_api_key_raises_config_error(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMConfigError):
        LLMConfig.from_env(base_url="https://api.openai.com/v1")


def test_grader_starter_todo_and_reference_solutions_pass():
    starter_results = grade_challenges(use_solutions=False)
    assert len(starter_results) == 4
    assert all(r.status == "TODO" for r in starter_results)

    sol_results = grade_challenges(use_solutions=True)
    assert len(sol_results) == 4
    assert all(r.status == "PASS" for r in sol_results), sol_results


def test_quiz_and_review_sessions_and_report(tmp_path):
    store = SelfTestStore(tmp_path / "session.db")
    outputs = []
    items = store.list_questions(topic="runtime", source="builtin")
    answers = iter(["C", "T", "ABC"])
    sid, correct, answered = run_quiz_session(
        items,
        store,
        mode="quiz",
        topic="runtime",
        source="builtin",
        input_fn=lambda _prompt: next(answers),
        print_fn=outputs.append,
    )
    assert sid == 1
    assert (correct, answered) == (2, 3)
    assert store.get_wrong_qids() == ["RT-02"]

    review_inputs = iter(["我的简答笔记", "2", "q"])
    review_sid, rated = run_review_session(
        "checkpoint", store, input_fn=lambda _p: next(review_inputs), print_fn=outputs.append
    )
    assert review_sid == 2
    assert rated == 1
    assert store.get_latest_review_scores() == {"RV-01": 2}
    assert "我的简答笔记" in format_history(store, session_id=review_sid)

    report = format_report(store, challenge_results=grade_challenges(use_solutions=True))
    assert "累计作答记录: 3 条" in report
    assert "错题本待重练: 1 题 (RT-02)" in report
    assert "工程复盘题自评: 已评 1/10 题，完全掌握 1 题" in report
    assert "动手编程挑战: 通过 4/4 题" in report


def test_cli_refresh_mock_batches_history_and_report(tmp_path):
    db = str(tmp_path / "cli.db")
    assert cli_main(["--db", db, "refresh", "--mock", "--count", "3"]) == 0
    assert cli_main(["--db", db, "refresh", "--mock", "--count", "2", "--dry-run"]) == 0
    assert cli_main(["--db", db, "batches"]) == 0
    assert cli_main(["--db", db, "history"]) == 0
    assert cli_main(["--db", db, "challenges", "--verify-solutions"]) == 0
    assert cli_main(["--db", db, "challenges"]) == 1
    assert cli_main(["--db", db, "report"]) == 0
