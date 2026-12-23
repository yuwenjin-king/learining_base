"""自测答题历史、大模型刷新题库、每次答题记录、错题本与掌握度统计（SQLite 持久化）。"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .question_bank import QUESTIONS, TOPICS, Question


@dataclass(frozen=True)
class TopicMastery:
    topic: str
    title: str
    total_questions: int
    attempted_questions: int
    correct_attempts: int
    total_attempts: int
    latest_correct: int

    @property
    def accuracy(self) -> float:
        return (self.correct_attempts / self.total_attempts) if self.total_attempts else 0.0

    @property
    def mastery_rate(self) -> float:
        return (self.latest_correct / self.total_questions) if self.total_questions else 0.0


@dataclass(frozen=True)
class GeneratedBatch:
    batch_id: str
    topic: str
    model: str
    question_count: int
    active_count: int
    created_at: float


@dataclass(frozen=True)
class QuizSessionRecord:
    session_id: int
    mode: str
    topic: str
    source: str
    started_at: float
    finished_at: Optional[float]
    total_questions: int
    answered_count: int
    correct_count: int

    @property
    def accuracy(self) -> float:
        return (self.correct_count / self.answered_count) if self.answered_count else 0.0


@dataclass(frozen=True)
class AttemptDetail:
    attempt_id: int
    session_id: Optional[int]
    qid: str
    topic: str
    question_source: str
    prompt_snapshot: str
    user_answer: str
    correct_answer: str
    is_correct: bool
    explanation_snapshot: str
    answered_at: float


@dataclass(frozen=True)
class StoredQuestion:
    question: Question
    source: str  # builtin | generated
    batch_id: Optional[str] = None
    model: Optional[str] = None


class SelfTestStore:
    def __init__(self, db_path: str | Path = "data/self_test_history.db"):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_column(self, conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
        existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS quiz_sessions (
                    session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mode TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    source TEXT NOT NULL,
                    started_at REAL NOT NULL,
                    finished_at REAL,
                    total_questions INTEGER NOT NULL DEFAULT 0,
                    answered_count INTEGER NOT NULL DEFAULT 0,
                    correct_count INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS generated_questions (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    qid TEXT NOT NULL UNIQUE,
                    batch_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    qtype TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    options_json TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    reference TEXT NOT NULL,
                    model TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_gen_q_active ON generated_questions (is_active, topic, seq);
                CREATE INDEX IF NOT EXISTS idx_gen_q_batch ON generated_questions (batch_id);

                CREATE TABLE IF NOT EXISTS quiz_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER,
                    qid TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    question_source TEXT NOT NULL DEFAULT 'builtin',
                    prompt_snapshot TEXT NOT NULL DEFAULT '',
                    user_answer TEXT NOT NULL,
                    correct_answer TEXT NOT NULL DEFAULT '',
                    is_correct INTEGER NOT NULL,
                    explanation_snapshot TEXT NOT NULL DEFAULT '',
                    answered_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_attempts_qid ON quiz_attempts (qid, id DESC);

                CREATE TABLE IF NOT EXISTS review_ratings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER,
                    rid TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    score INTEGER NOT NULL, -- 0=未掌握, 1=部分掌握, 2=完全掌握
                    note TEXT NOT NULL DEFAULT '',
                    rated_at REAL NOT NULL
                );
                """
            )
            # 兼容旧版数据库结构：按需补列，不破坏历史记录
            self._ensure_column(conn, "quiz_attempts", "session_id", "INTEGER")
            self._ensure_column(conn, "quiz_attempts", "question_source", "TEXT NOT NULL DEFAULT 'builtin'")
            self._ensure_column(conn, "quiz_attempts", "prompt_snapshot", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "quiz_attempts", "correct_answer", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "quiz_attempts", "explanation_snapshot", "TEXT NOT NULL DEFAULT ''")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_attempts_session ON quiz_attempts (session_id, id ASC)")
            self._ensure_column(conn, "review_ratings", "session_id", "INTEGER")
            self._ensure_column(conn, "review_ratings", "note", "TEXT NOT NULL DEFAULT ''")

    # --- 每次答题会话记录 ---

    def start_session(
        self,
        mode: str,
        topic: str,
        source: str,
        total_questions: int,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO quiz_sessions (mode, topic, source, started_at, total_questions)
                VALUES (?, ?, ?, ?, ?)
                """,
                (mode, topic, source, time.time(), total_questions),
            )
            return int(cur.lastrowid)

    def finish_session(self, session_id: int, answered_count: int, correct_count: int) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE quiz_sessions
                SET finished_at = ?,
                    answered_count = ?,
                    correct_count = ?
                WHERE session_id = ?
                """,
                (time.time(), answered_count, correct_count, session_id),
            )

    def record_attempt(
        self,
        qid: str,
        topic: str,
        user_answer: frozenset[str],
        is_correct: bool,
        *,
        session_id: Optional[int] = None,
        question_source: str = "builtin",
        prompt_snapshot: str = "",
        correct_answer: Optional[frozenset[str]] = None,
        explanation_snapshot: str = "",
    ) -> int:
        ans_str = "".join(sorted(user_answer))
        correct_str = "".join(sorted(correct_answer)) if correct_answer is not None else ""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO quiz_attempts (
                    session_id, qid, topic, question_source,
                    prompt_snapshot, user_answer, correct_answer,
                    is_correct, explanation_snapshot, answered_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    qid,
                    topic,
                    question_source,
                    prompt_snapshot,
                    ans_str,
                    correct_str,
                    int(is_correct),
                    explanation_snapshot,
                    time.time(),
                ),
            )
            return int(cur.lastrowid)

    def record_review_rating(
        self,
        rid: str,
        topic: str,
        score: int,
        *,
        session_id: Optional[int] = None,
        note: str = "",
    ) -> None:
        if score not in (0, 1, 2):
            raise ValueError("score 必须为 0、1 或 2")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO review_ratings (session_id, rid, topic, score, note, rated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, rid, topic, score, note, time.time()),
            )

    def list_sessions(self, *, limit: int = 20) -> list[QuizSessionRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM quiz_sessions
                ORDER BY session_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            QuizSessionRecord(
                session_id=int(r["session_id"]),
                mode=r["mode"],
                topic=r["topic"],
                source=r["source"],
                started_at=float(r["started_at"]),
                finished_at=float(r["finished_at"]) if r["finished_at"] is not None else None,
                total_questions=int(r["total_questions"]),
                answered_count=int(r["answered_count"]),
                correct_count=int(r["correct_count"]),
            )
            for r in rows
        ]

    def get_session(self, session_id: int) -> Optional[QuizSessionRecord]:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM quiz_sessions WHERE session_id = ?", (session_id,)).fetchone()
        if r is None:
            return None
        return QuizSessionRecord(
            session_id=int(r["session_id"]),
            mode=r["mode"],
            topic=r["topic"],
            source=r["source"],
            started_at=float(r["started_at"]),
            finished_at=float(r["finished_at"]) if r["finished_at"] is not None else None,
            total_questions=int(r["total_questions"]),
            answered_count=int(r["answered_count"]),
            correct_count=int(r["correct_count"]),
        )

    def get_session_attempts(self, session_id: int) -> list[AttemptDetail]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM quiz_attempts
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
        return [
            AttemptDetail(
                attempt_id=int(r["id"]),
                session_id=int(r["session_id"]) if r["session_id"] is not None else None,
                qid=r["qid"],
                topic=r["topic"],
                question_source=r["question_source"],
                prompt_snapshot=r["prompt_snapshot"],
                user_answer=r["user_answer"],
                correct_answer=r["correct_answer"],
                is_correct=bool(r["is_correct"]),
                explanation_snapshot=r["explanation_snapshot"],
                answered_at=float(r["answered_at"]),
            )
            for r in rows
        ]

    def get_session_review_ratings(self, session_id: int) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT rid, topic, score, note, rated_at
                FROM review_ratings
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def total_attempts_count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM quiz_attempts").fetchone()[0])

    # --- 大模型刷新题库存储 ---

    def _row_to_stored_question(self, row: sqlite3.Row) -> StoredQuestion:
        ans_raw = row["answer"]
        answer = frozenset(ans_raw.split(",") if "," in ans_raw else list(ans_raw))
        q = Question(
            qid=row["qid"],
            topic=row["topic"],
            qtype=row["qtype"],
            prompt=row["prompt"],
            options=json.loads(row["options_json"]),
            answer=answer,
            explanation=row["explanation"],
            reference=row["reference"],
        )
        return StoredQuestion(
            question=q,
            source="generated",
            batch_id=row["batch_id"],
            model=row["model"],
        )

    def save_generated_questions(
        self,
        questions: list[Question],
        *,
        model: str,
        replace_active: bool = False,
        topic: str = "all",
    ) -> tuple[str, list[StoredQuestion]]:
        """保存大模型新生成的题目，分配全局唯一 AI-xxx 题号；replace_active 不删历史作答。"""
        ts = time.time()
        batch_id = f"batch-{int(ts * 1000)}"
        saved: list[StoredQuestion] = []

        with self._connect() as conn:
            if replace_active:
                if topic == "all":
                    conn.execute("UPDATE generated_questions SET is_active = 0 WHERE is_active = 1")
                else:
                    conn.execute(
                        "UPDATE generated_questions SET is_active = 0 WHERE is_active = 1 AND topic = ?",
                        (topic,),
                    )

            max_seq = int(conn.execute("SELECT COALESCE(MAX(seq), 0) FROM generated_questions").fetchone()[0])
            for offset, q in enumerate(questions, start=1):
                qid = f"AI-{max_seq + offset:03d}"
                ans_str = "".join(sorted(q.answer))
                conn.execute(
                    """
                    INSERT INTO generated_questions (
                        qid, batch_id, topic, qtype, prompt, options_json,
                        answer, explanation, reference, model, is_active, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        qid,
                        batch_id,
                        q.topic,
                        q.qtype,
                        q.prompt,
                        json.dumps(q.options, ensure_ascii=False),
                        ans_str,
                        q.explanation,
                        q.reference,
                        model,
                        ts,
                    ),
                )
                saved.append(
                    StoredQuestion(
                        question=Question(
                            qid=qid,
                            topic=q.topic,
                            qtype=q.qtype,
                            prompt=q.prompt,
                            options=q.options,
                            answer=q.answer,
                            explanation=q.explanation,
                            reference=q.reference,
                        ),
                        source="generated",
                        batch_id=batch_id,
                        model=model,
                    )
                )
        return batch_id, saved

    def list_batches(self, *, limit: int = 20) -> list[GeneratedBatch]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT batch_id,
                       CASE WHEN COUNT(DISTINCT topic) = 1 THEN MIN(topic) ELSE 'mixed' END AS topic,
                       model,
                       COUNT(*) AS question_count,
                       SUM(is_active) AS active_count,
                       MIN(created_at) AS created_at
                FROM generated_questions
                GROUP BY batch_id, model
                ORDER BY created_at DESC, batch_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            GeneratedBatch(
                batch_id=r["batch_id"],
                topic=r["topic"],
                model=r["model"],
                question_count=int(r["question_count"]),
                active_count=int(r["active_count"] or 0),
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    def count_active_generated_questions(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM generated_questions WHERE is_active = 1").fetchone()[0])

    def list_questions(self, *, topic: str = "all", source: str = "all") -> list[StoredQuestion]:
        if topic != "all" and topic not in TOPICS:
            raise ValueError(f"未知主题 {topic!r}，可选: {['all', *TOPICS.keys()]}")
        if source not in {"all", "builtin", "generated"}:
            raise ValueError(f"未知题源 {source!r}，可选: ['all', 'builtin', 'generated']")

        items: list[StoredQuestion] = []
        if source in {"all", "builtin"}:
            for q in QUESTIONS:
                if topic == "all" or q.topic == topic:
                    items.append(StoredQuestion(question=q, source="builtin"))

        if source in {"all", "generated"}:
            with self._connect() as conn:
                if topic == "all":
                    rows = conn.execute(
                        "SELECT * FROM generated_questions WHERE is_active = 1 ORDER BY seq ASC"
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM generated_questions WHERE is_active = 1 AND topic = ? ORDER BY seq ASC",
                        (topic,),
                    ).fetchall()
            items.extend(self._row_to_stored_question(r) for r in rows)
        return items

    def get_question_by_qid(self, qid: str) -> Optional[StoredQuestion]:
        for q in QUESTIONS:
            if q.qid == qid:
                return StoredQuestion(question=q, source="builtin")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM generated_questions WHERE qid = ?",
                (qid,),
            ).fetchone()
        return self._row_to_stored_question(row) if row else None

    def get_wrong_qids(self) -> list[str]:
        """返回最近一次作答仍为错误的题号列表（含内置题与大模型生成题）。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT qid, is_correct
                FROM quiz_attempts
                WHERE id IN (SELECT MAX(id) FROM quiz_attempts GROUP BY qid)
                ORDER BY id ASC
                """
            ).fetchall()
        return [r["qid"] for r in rows if r["is_correct"] == 0]

    def get_recent_prompts(self, *, topic: str = "all", limit: int = 20) -> list[str]:
        prompts = [sq.question.prompt for sq in self.list_questions(topic=topic, source="all")]
        return prompts[-limit:]

    def get_topic_mastery(self) -> list[TopicMastery]:
        with self._connect() as conn:
            totals_rows = conn.execute(
                """
                SELECT topic,
                       COUNT(*) AS total_attempts,
                       SUM(is_correct) AS correct_attempts
                FROM quiz_attempts
                GROUP BY topic
                """
            ).fetchall()
            latest_rows = conn.execute(
                """
                SELECT qid, topic, is_correct
                FROM quiz_attempts
                WHERE id IN (SELECT MAX(id) FROM quiz_attempts GROUP BY qid)
                """
            ).fetchall()

        totals_map = {r["topic"]: r for r in totals_rows}
        active_qids: dict[str, set[str]] = {t: set() for t in TOPICS}
        for sq in self.list_questions(topic="all", source="all"):
            active_qids[sq.question.topic].add(sq.question.qid)

        attempted_active: dict[str, int] = {t: 0 for t in TOPICS}
        latest_correct_active: dict[str, int] = {t: 0 for t in TOPICS}
        for r in latest_rows:
            t = r["topic"]
            if t in active_qids and r["qid"] in active_qids[t]:
                attempted_active[t] += 1
                if r["is_correct"] == 1:
                    latest_correct_active[t] += 1

        results: list[TopicMastery] = []
        for topic, title in TOPICS.items():
            row = totals_map.get(topic)
            results.append(
                TopicMastery(
                    topic=topic,
                    title=title,
                    total_questions=len(active_qids[topic]),
                    attempted_questions=attempted_active[topic],
                    correct_attempts=int(row["correct_attempts"] or 0) if row else 0,
                    total_attempts=int(row["total_attempts"]) if row else 0,
                    latest_correct=latest_correct_active[topic],
                )
            )
        return results

    def get_latest_review_scores(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT rid, score
                FROM review_ratings
                WHERE id IN (SELECT MAX(id) FROM review_ratings GROUP BY rid)
                """
            ).fetchall()
        return {r["rid"]: int(r["score"]) for r in rows}
