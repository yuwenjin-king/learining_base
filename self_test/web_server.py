"""Agent Runtime + Workflow Engine 知识自测本地 Web 服务（零外部依赖）。

启动方式：
    python3 -m self_test.web_server
    python3 -m self_test.web_server --port 8765 --db data/self_test_history.db
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import re
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, urlparse

from . import solutions
from .grader import grade_challenges
from .llm_generator import LLMConfig, LLMConfigError, LLMResponseError, generate_questions
from .question_bank import REVIEW_QUESTIONS, TOPICS, parse_answer_input
from .store import SelfTestStore, StoredQuestion

STATIC_DIR = Path(__file__).resolve().parent / "web"

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
}

SOLUTION_MAP = {
    "c1": [solutions.transition_with_guard],
    "c2": [solutions.claim_task_cas, solutions.complete_task_fenced],
    "c3": [solutions.compute_backoff_delay, solutions.idempotent_save],
    "c4": [solutions.replay_activity_step],
}


def _fmt_ts(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def _serialize_question(sq: StoredQuestion, *, include_answer: bool = False) -> dict[str, Any]:
    q = sq.question
    data: dict[str, Any] = {
        "qid": q.qid,
        "topic": q.topic,
        "topic_title": TOPICS[q.topic],
        "qtype": q.qtype,
        "prompt": q.prompt,
        "options": q.options,
        "source": sq.source,
        "batch_id": sq.batch_id,
        "model": sq.model,
    }
    if include_answer:
        data["answer"] = sorted(q.answer)
        data["explanation"] = q.explanation
        data["reference"] = q.reference
    return data


def _llm_env_status() -> dict[str, Any]:
    base_url = (
        os.getenv("LLM_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    ).rstrip("/")
    model = os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
    if os.getenv("LLM_API_KEY"):
        env_source = "LLM_API_KEY"
        configured = True
    elif os.getenv("OPENAI_API_KEY"):
        env_source = "OPENAI_API_KEY"
        configured = True
    elif "localhost" in base_url or "127.0.0.1" in base_url:
        env_source = "local"
        configured = True
    else:
        env_source = ""
        configured = False
    return {
        "configured": configured,
        "env_source": env_source,
        "base_url": base_url,
        "model": model,
    }


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    db_path: str | Path = "data/self_test_history.db",
    completion_fn: Optional[Callable[[LLMConfig, list[dict[str, str]]], str]] = None,
) -> ThreadingHTTPServer:
    store = SelfTestStore(db_path)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # 保持终端输出简洁；如需调试可自行开启
            return

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_static(self, rel_path: str) -> None:
            static_root = STATIC_DIR.resolve()
            target = (static_root / rel_path).resolve()
            if not target.is_relative_to(static_root) or not target.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            mime = MIME_TYPES.get(target.suffix, "application/octet-stream")
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"请求体不是合法 JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError("请求体顶层必须是 JSON 对象")
            return obj

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if path in {"/", "/index.html"}:
                self._send_static("index.html")
                return
            if path.startswith("/static/"):
                self._send_static(path[len("/static/") :])
                return

            if path == "/api/overview":
                mastery = []
                weak_topics = []
                for tm in store.get_topic_mastery():
                    if tm.attempted_questions == 0:
                        state = "untested"
                        weak_topics.append(tm.title)
                    elif tm.mastery_rate >= 0.85:
                        state = "mastered"
                    elif tm.mastery_rate >= 0.6:
                        state = "reviewing"
                        weak_topics.append(tm.title)
                    else:
                        state = "weak"
                        weak_topics.append(tm.title)
                    mastery.append(
                        {
                            "topic": tm.topic,
                            "title": tm.title,
                            "total_questions": tm.total_questions,
                            "attempted_questions": tm.attempted_questions,
                            "latest_correct": tm.latest_correct,
                            "total_attempts": tm.total_attempts,
                            "correct_attempts": tm.correct_attempts,
                            "accuracy": round(tm.accuracy * 100, 1) if tm.total_attempts else None,
                            "mastery_rate": round(tm.mastery_rate * 100, 1),
                            "state": state,
                        }
                    )

                challenges = grade_challenges(use_solutions=False)
                review_scores = store.get_latest_review_scores()
                latest_sessions = store.list_sessions(limit=1)
                latest_session = None
                if latest_sessions:
                    s = latest_sessions[0]
                    latest_session = {
                        "session_id": s.session_id,
                        "mode": s.mode,
                        "topic": s.topic,
                        "source": s.source,
                        "started_at": _fmt_ts(s.started_at),
                        "answered_count": s.answered_count,
                        "correct_count": s.correct_count,
                        "accuracy": round(s.accuracy * 100, 1) if s.answered_count else 0.0,
                    }

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "topics": [{"key": k, "title": v} for k, v in TOPICS.items()],
                        "mastery": mastery,
                        "weak_topics": weak_topics[:3],
                        "stats": {
                            "builtin_questions": len(store.list_questions(source="builtin")),
                            "active_generated_questions": store.count_active_generated_questions(),
                            "total_attempts": store.total_attempts_count(),
                            "total_sessions": len(store.list_sessions(limit=10000)),
                            "wrong_count": len(store.get_wrong_qids()),
                            "wrong_qids": store.get_wrong_qids(),
                            "review_rated": len(review_scores),
                            "review_total": len(REVIEW_QUESTIONS),
                            "review_mastered": sum(1 for v in review_scores.values() if v == 2),
                            "challenges_passed": sum(1 for r in challenges if r.status == "PASS"),
                            "challenges_total": len(challenges),
                        },
                        "latest_session": latest_session,
                        "llm": _llm_env_status(),
                    },
                )
                return

            if path == "/api/questions":
                mode = (query.get("mode", ["quiz"])[0]).strip()
                topic = (query.get("topic", ["all"])[0]).strip()
                source = (query.get("source", ["all"])[0]).strip()
                limit = int(query.get("limit", ["0"])[0] or "0")
                shuffle = query.get("shuffle", ["false"])[0].lower() in {"1", "true", "yes"}
                try:
                    if mode == "wrong":
                        items = [
                            sq
                            for qid in store.get_wrong_qids()
                            if (sq := store.get_question_by_qid(qid)) is not None
                        ]
                        if topic != "all":
                            items = [sq for sq in items if sq.question.topic == topic]
                    else:
                        items = store.list_questions(topic=topic, source=source)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return

                if shuffle:
                    random.shuffle(items)
                if limit > 0:
                    items = items[:limit]
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "mode": mode,
                        "topic": topic,
                        "source": source,
                        "count": len(items),
                        "questions": [_serialize_question(sq, include_answer=False) for sq in items],
                    },
                )
                return

            if path == "/api/review":
                scores = store.get_latest_review_scores()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "items": [
                            {
                                "rid": r.rid,
                                "topic": r.topic,
                                "topic_title": TOPICS[r.topic],
                                "prompt": r.prompt,
                                "key_points": list(r.key_points),
                                "reference": r.reference,
                                "latest_score": scores.get(r.rid),
                            }
                            for r in REVIEW_QUESTIONS
                        ]
                    },
                )
                return

            if path == "/api/batches":
                batches = store.list_batches(limit=50)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "batches": [
                            {
                                "batch_id": b.batch_id,
                                "topic": b.topic,
                                "model": b.model,
                                "question_count": b.question_count,
                                "active_count": b.active_count,
                                "created_at": _fmt_ts(b.created_at),
                            }
                            for b in batches
                        ]
                    },
                )
                return

            if path == "/api/history":
                limit = min(200, max(1, int(query.get("limit", ["50"])[0] or "50")))
                sessions = store.list_sessions(limit=limit)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "sessions": [
                            {
                                "session_id": s.session_id,
                                "mode": s.mode,
                                "topic": s.topic,
                                "source": s.source,
                                "started_at": _fmt_ts(s.started_at),
                                "finished_at": _fmt_ts(s.finished_at),
                                "total_questions": s.total_questions,
                                "answered_count": s.answered_count,
                                "correct_count": s.correct_count,
                                "accuracy": round(s.accuracy * 100, 1) if s.answered_count else None,
                            }
                            for s in sessions
                        ]
                    },
                )
                return

            m_hist = re.fullmatch(r"/api/history/(\d+)", path)
            if m_hist:
                session_id = int(m_hist.group(1))
                sess = store.get_session(session_id)
                if sess is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"未找到记录 #{session_id}"})
                    return
                if sess.mode == "review":
                    ratings = store.get_session_review_ratings(session_id)
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "session": {
                                "session_id": sess.session_id,
                                "mode": sess.mode,
                                "topic": sess.topic,
                                "source": sess.source,
                                "started_at": _fmt_ts(sess.started_at),
                                "answered_count": sess.answered_count,
                                "correct_count": sess.correct_count,
                                "accuracy": round(sess.accuracy * 100, 1) if sess.answered_count else None,
                            },
                            "review_ratings": [
                                {
                                    "rid": r["rid"],
                                    "topic": r["topic"],
                                    "score": r["score"],
                                    "note": r["note"],
                                    "rated_at": _fmt_ts(r["rated_at"]),
                                }
                                for r in ratings
                            ],
                            "attempts": [],
                        },
                    )
                    return

                attempts = store.get_session_attempts(session_id)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "session": {
                            "session_id": sess.session_id,
                            "mode": sess.mode,
                            "topic": sess.topic,
                            "source": sess.source,
                            "started_at": _fmt_ts(sess.started_at),
                            "answered_count": sess.answered_count,
                            "correct_count": sess.correct_count,
                            "accuracy": round(sess.accuracy * 100, 1) if sess.answered_count else None,
                        },
                        "attempts": [
                            {
                                "attempt_id": a.attempt_id,
                                "qid": a.qid,
                                "topic": a.topic,
                                "topic_title": TOPICS.get(a.topic, a.topic),
                                "question_source": a.question_source,
                                "prompt_snapshot": a.prompt_snapshot,
                                "user_answer": a.user_answer,
                                "correct_answer": a.correct_answer,
                                "is_correct": a.is_correct,
                                "explanation_snapshot": a.explanation_snapshot,
                                "answered_at": _fmt_ts(a.answered_at),
                            }
                            for a in attempts
                        ],
                        "review_ratings": [],
                    },
                )
                return

            if path == "/api/challenges":
                use_solutions = query.get("verify_solutions", ["false"])[0].lower() in {"1", "true", "yes"}
                results = grade_challenges(use_solutions=use_solutions)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "passed": sum(1 for r in results if r.status == "PASS"),
                        "total": len(results),
                        "challenges": [
                            {
                                "cid": r.cid,
                                "title": r.title,
                                "status": r.status,
                                "message": r.message,
                                "file_path": r.file_path,
                                "hint": r.hint,
                            }
                            for r in results
                        ],
                    },
                )
                return

            m_sol = re.fullmatch(r"/api/challenges/(c[1-4])/solution", path)
            if m_sol:
                cid = m_sol.group(1)
                code = "\n\n".join(inspect.getsource(fn) for fn in SOLUTION_MAP[cid])
                self._send_json(HTTPStatus.OK, {"cid": cid, "code": code})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/sessions/start":
                mode = str(body.get("mode", "quiz")).strip()
                topic = str(body.get("topic", "all")).strip()
                source = str(body.get("source", "all")).strip()
                total_questions = int(body.get("total_questions", 0))
                session_id = store.start_session(
                    mode=mode,
                    topic=topic,
                    source=source,
                    total_questions=max(0, total_questions),
                )
                self._send_json(HTTPStatus.OK, {"session_id": session_id})
                return

            m_ans = re.fullmatch(r"/api/sessions/(\d+)/answer", path)
            if m_ans:
                session_id = int(m_ans.group(1))
                sess = store.get_session(session_id)
                if sess is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"未找到会话 #{session_id}"})
                    return
                qid = str(body.get("qid", "")).strip()
                sq = store.get_question_by_qid(qid)
                if sq is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"未找到题目 {qid!r}"})
                    return

                raw_ans = body.get("answer", "")
                if isinstance(raw_ans, list):
                    user_ans = frozenset(str(a).strip().upper() for a in raw_ans if str(a).strip())
                else:
                    user_ans = parse_answer_input(str(raw_ans), sq.question.qtype)

                q = sq.question
                is_correct = user_ans == q.answer
                store.record_attempt(
                    q.qid,
                    q.topic,
                    user_ans,
                    is_correct,
                    session_id=session_id,
                    question_source=sq.source,
                    prompt_snapshot=q.prompt,
                    correct_answer=q.answer,
                    explanation_snapshot=q.explanation,
                )
                # 同步刷新会话统计，确保中途关闭页面也不丢进度
                attempts = store.get_session_attempts(session_id)
                store.finish_session(session_id, len(attempts), sum(1 for a in attempts if a.is_correct))

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "session_id": session_id,
                        "qid": q.qid,
                        "user_answer": sorted(user_ans),
                        "correct_answer": sorted(q.answer),
                        "is_correct": is_correct,
                        "explanation": q.explanation,
                        "reference": q.reference,
                        "answered_count": len(attempts),
                        "correct_count": sum(1 for a in attempts if a.is_correct),
                    },
                )
                return

            m_fin = re.fullmatch(r"/api/sessions/(\d+)/finish", path)
            if m_fin:
                session_id = int(m_fin.group(1))
                sess = store.get_session(session_id)
                if sess is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"未找到会话 #{session_id}"})
                    return
                attempts = store.get_session_attempts(session_id)
                answered = len(attempts)
                correct = sum(1 for a in attempts if a.is_correct)
                store.finish_session(session_id, answered, correct)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "session_id": session_id,
                        "answered_count": answered,
                        "correct_count": correct,
                        "accuracy": round(correct / answered * 100, 1) if answered else 0.0,
                    },
                )
                return

            if path == "/api/review/submit":
                raw_ratings = body.get("ratings", [])
                if not isinstance(raw_ratings, list) or not raw_ratings:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "ratings 不能为空"})
                    return
                topic = str(body.get("topic", "all")).strip()
                review_map = {r.rid: r for r in REVIEW_QUESTIONS}
                session_id = store.start_session("review", topic, "builtin", len(raw_ratings))
                rated = 0
                full_count = 0
                for item in raw_ratings:
                    if not isinstance(item, dict):
                        continue
                    rid = str(item.get("rid", "")).strip()
                    score = item.get("score")
                    note = str(item.get("note", "")).strip()
                    if rid not in review_map or score not in (0, 1, 2):
                        continue
                    store.record_review_rating(
                        rid,
                        review_map[rid].topic,
                        int(score),
                        session_id=session_id,
                        note=note,
                    )
                    rated += 1
                    if score == 2:
                        full_count += 1
                store.finish_session(session_id, rated, full_count)
                self._send_json(
                    HTTPStatus.OK,
                    {"session_id": session_id, "rated": rated, "full_mastered": full_count},
                )
                return

            if path == "/api/llm/refresh":
                topic = str(body.get("topic", "all")).strip()
                count = int(body.get("count", 5))
                mock = bool(body.get("mock", False))
                dry_run = bool(body.get("dry_run", False))
                replace_active = bool(body.get("replace_active", False))
                base_url = str(body.get("base_url", "")).strip() or None
                model = str(body.get("model", "")).strip() or None
                api_key_env = str(body.get("api_key_env", "")).strip() or None
                temperature = float(body.get("temperature", 0.7))

                avoid = store.get_recent_prompts(topic=topic, limit=25)
                try:
                    cfg = None
                    if not mock:
                        cfg = LLMConfig.from_env(
                            base_url=base_url,
                            model=model,
                            api_key_env=api_key_env,
                            temperature=temperature,
                        )
                    model_name, new_qs = generate_questions(
                        topic=topic,
                        count=count,
                        config=cfg,
                        avoid_prompts=avoid,
                        mock=mock,
                        completion_fn=completion_fn,
                    )
                except (LLMConfigError, LLMResponseError, ValueError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return

                if dry_run:
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "dry_run": True,
                            "model": model_name,
                            "batch_id": None,
                            "count": len(new_qs),
                            "questions": [
                                {
                                    "qid": f"PREVIEW-{i + 1}",
                                    "topic": q.topic,
                                    "topic_title": TOPICS[q.topic],
                                    "qtype": q.qtype,
                                    "prompt": q.prompt,
                                    "options": q.options,
                                    "answer": sorted(q.answer),
                                    "explanation": q.explanation,
                                    "reference": q.reference,
                                }
                                for i, q in enumerate(new_qs)
                            ],
                        },
                    )
                    return

                batch_id, saved = store.save_generated_questions(
                    new_qs,
                    model=model_name,
                    replace_active=replace_active,
                    topic=topic,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "dry_run": False,
                        "model": model_name,
                        "batch_id": batch_id,
                        "count": len(saved),
                        "questions": [_serialize_question(sq, include_answer=True) for sq in saved],
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="启动 Agent Runtime 知识自测 Web 页面")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", default="data/self_test_history.db")
    args = parser.parse_args(argv)

    server = create_server(host=args.host, port=args.port, db_path=args.db)
    print(f"知识自测 Web 页面已启动: http://{args.host}:{args.port}")
    print(f"数据库路径: {args.db}（按 Ctrl+C 停止）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止 Web 服务。")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
