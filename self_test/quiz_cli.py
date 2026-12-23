"""Agent Runtime + Workflow Engine 知识自测 CLI（支持大模型刷新题库与完整答题记录）。

子命令：
    python3 -m self_test.quiz_cli refresh [--topic all|...] [--count 5] [--model ...] [--base-url ...] [--mock] [--replace-active]
    python3 -m self_test.quiz_cli batches
    python3 -m self_test.quiz_cli quiz [--topic all|...] [--source all|builtin|generated] [--limit N] [--shuffle] [--seed S]
    python3 -m self_test.quiz_cli wrong
    python3 -m self_test.quiz_cli review [--topic all|...]
    python3 -m self_test.quiz_cli history [--limit 20] [--session ID]
    python3 -m self_test.quiz_cli challenges [--verify-solutions] [--show-solution c1|c2|c3|c4]
    python3 -m self_test.quiz_cli report
"""

from __future__ import annotations

import argparse
import inspect
import random
from datetime import datetime
from typing import Callable, Optional

from . import solutions
from .grader import ChallengeResult, grade_challenges
from .llm_generator import LLMConfig, LLMConfigError, LLMResponseError, generate_questions
from .question_bank import REVIEW_QUESTIONS, TOPICS, parse_answer_input
from .store import SelfTestStore, StoredQuestion

SOLUTION_MAP = {
    "c1": [solutions.transition_with_guard],
    "c2": [solutions.claim_task_cas, solutions.complete_task_fenced],
    "c3": [solutions.compute_backoff_delay, solutions.idempotent_save],
    "c4": [solutions.replay_activity_step],
}

QTYPE_LABEL = {
    "single": "单选",
    "multi": "多选（如 ABC）",
    "tf": "判断（T/F）",
}

SOURCE_LABEL = {
    "builtin": "内置题库",
    "generated": "AI 生成",
}


def _fmt_ts(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def run_quiz_session(
    items: list[StoredQuestion],
    store: SelfTestStore,
    *,
    mode: str = "quiz",
    topic: str = "all",
    source: str = "all",
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> tuple[int, int, int]:
    if not items:
        print_fn("当前筛选条件下没有题目。")
        return 0, 0, 0

    session_id = store.start_session(mode=mode, topic=topic, source=source, total_questions=len(items))
    correct_count = 0
    answered = 0
    print_fn(f"本次答题记录 ID: #{session_id} | 共 {len(items)} 题（输入 q 可随时退出并保存已答记录）。\n")

    try:
        for idx, sq in enumerate(items, start=1):
            q = sq.question
            src_tag = SOURCE_LABEL.get(sq.source, sq.source)
            if sq.model:
                src_tag += f":{sq.model}"
            print_fn(f"[{idx}/{len(items)}] ({q.qid} | {src_tag} | {TOPICS[q.topic]} | {QTYPE_LABEL[q.qtype]})")
            print_fn(q.prompt)
            for key, text in q.options.items():
                print_fn(f"  {key}. {text}")

            raw = input_fn("你的答案 > ").strip()
            if raw.lower() in {"q", "quit", "exit"}:
                print_fn("已退出本次测验，之前已答记录已保存。")
                break

            user_ans = parse_answer_input(raw, q.qtype)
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
            answered += 1

            correct_str = "".join(sorted(q.answer))
            if is_correct:
                correct_count += 1
                print_fn("  ✅ 回答正确！")
            else:
                got_str = "".join(sorted(user_ans)) or "(空)"
                print_fn(f"  ❌ 回答错误（你的答案: {got_str}，正确答案: {correct_str}）")
            print_fn(f"  解析: {q.explanation}")
            print_fn(f"  参考: {q.reference}\n")
    finally:
        store.finish_session(session_id, answered, correct_count)

    if answered > 0:
        pct = correct_count / answered * 100
        print_fn(f"本次成绩 (记录 #{session_id}): {correct_count}/{answered} ({pct:.1f}%)")
        print_fn(f"回看本次明细: python3 -m self_test.quiz_cli history --session {session_id}")
        if pct >= 85:
            print_fn("评价: 理论掌握扎实！建议继续完成 `challenges` 编程挑战或用 `refresh` 刷新新题巩固。")
        elif pct >= 60:
            print_fn("评价: 基础不错，建议运行 `wrong` 刷一遍错题并回看对应示例。")
        else:
            print_fn("评价: 建议先对照 `report` 中薄弱主题复习手册和对应 phase 示例。")
    return session_id, correct_count, answered


def run_review_session(
    topic: str,
    store: SelfTestStore,
    *,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> tuple[int, int]:
    items = [r for r in REVIEW_QUESTIONS if topic == "all" or r.topic == topic]
    if not items:
        print_fn("当前筛选条件下没有复盘问题。")
        return 0, 0

    session_id = store.start_session(mode="review", topic=topic, source="builtin", total_questions=len(items))
    rated = 0
    full_count = 0
    print_fn(f"=== 手册 15.2 工程复盘自检（记录 #{session_id} | 共 {len(items)} 题）===")
    print_fn("流程：先写下/口头组织思路，回车展开要点对照，再自评 0=未掌握 / 1=部分掌握 / 2=完全掌握。\n")

    try:
        for idx, item in enumerate(items, start=1):
            print_fn(f"[{idx}/{len(items)}] ({item.rid} | {TOPICS[item.topic]}) {item.prompt}")
            note = input_fn("  可输入你的简答笔记后回车查看要点（直接回车跳过，输入 q 退出）> ").strip()
            if note.lower() in {"q", "quit", "exit"}:
                break
            print_fn("  核心要点：")
            for pt in item.key_points:
                print_fn(f"    - {pt}")
            print_fn(f"  参考位置：{item.reference}")

            while True:
                raw_score = input_fn("  自评掌握度 [0/1/2，q 退出] > ").strip()
                if raw_score.lower() in {"q", "quit", "exit"}:
                    return session_id, rated
                if raw_score in {"0", "1", "2"}:
                    score = int(raw_score)
                    store.record_review_rating(
                        item.rid,
                        item.topic,
                        score,
                        session_id=session_id,
                        note=note,
                    )
                    rated += 1
                    if score == 2:
                        full_count += 1
                    print_fn("")
                    break
                print_fn("  请输入 0、1 或 2。")
    finally:
        store.finish_session(session_id, rated, full_count)
    return session_id, rated


def format_history(store: SelfTestStore, *, limit: int = 20, session_id: Optional[int] = None) -> str:
    if session_id is not None:
        sess = store.get_session(session_id)
        if sess is None:
            return f"未找到记录 #{session_id}。"
        lines = [
            f"=== 答题记录明细 #{sess.session_id} ===",
            f"时间: {_fmt_ts(sess.started_at)} | 模式: {sess.mode} | 主题: {sess.topic} | 题源: {sess.source}",
            f"成绩: {sess.correct_count}/{sess.answered_count} ({sess.accuracy * 100:.1f}%)"
            if sess.answered_count
            else "成绩: 未完成任何作答",
            "-" * 72,
        ]
        if sess.mode == "review":
            ratings = store.get_session_review_ratings(session_id)
            for r in ratings:
                lines.append(f"  [{r['rid']}] ({r['topic']}) 自评={r['score']}/2" + (f" | 笔记: {r['note']}" if r["note"] else ""))
            return "\n".join(lines)

        attempts = store.get_session_attempts(session_id)
        if not attempts:
            lines.append("  （本次会话暂无答题明细）")
            return "\n".join(lines)
        for idx, a in enumerate(attempts, start=1):
            mark = "✅" if a.is_correct else "❌"
            src = SOURCE_LABEL.get(a.question_source, a.question_source)
            lines.append(
                f"  {idx}. {mark} {a.qid} [{src}] 你的答案={a.user_answer or '(空)'} 正确答案={a.correct_answer or '-'}"
            )
            if a.prompt_snapshot:
                lines.append(f"     题干: {a.prompt_snapshot}")
            if not a.is_correct and a.explanation_snapshot:
                lines.append(f"     解析: {a.explanation_snapshot}")
        return "\n".join(lines)

    sessions = store.list_sessions(limit=limit)
    if not sessions:
        return "暂无答题记录。运行 `python3 -m self_test.quiz_cli quiz` 开始首次自测。"
    lines = [
        "=== 历史答题记录（最新在前）===",
        f"{'ID':>4s}  {'时间':19s}  {'模式':7s}  {'主题':11s}  {'题源':9s}  {'成绩':>10s}  {'正确率':>7s}",
        "-" * 78,
    ]
    for s in sessions:
        score = f"{s.correct_count}/{s.answered_count}"
        acc = f"{s.accuracy * 100:5.1f}%" if s.answered_count else "   --"
        lines.append(
            f"#{s.session_id:<3d}  {_fmt_ts(s.started_at)}  {s.mode:7s}  {s.topic:11s}  {s.source:9s}  {score:>10s}  {acc:>7s}"
        )
    lines.append("\n查看某次完整明细: python3 -m self_test.quiz_cli history --session <ID>")
    return "\n".join(lines)


def format_batches(store: SelfTestStore, *, limit: int = 20) -> str:
    batches = store.list_batches(limit=limit)
    if not batches:
        return "暂无大模型刷新批次。运行 `python3 -m self_test.quiz_cli refresh`（或 `--mock`）生成新题。"
    lines = [
        "=== 大模型刷题批次 ===",
        f"{'Batch ID':22s}  {'时间':19s}  {'主题':11s}  {'模型':20s}  {'有效/总数':>9s}",
        "-" * 88,
    ]
    for b in batches:
        lines.append(
            f"{b.batch_id:22s}  {_fmt_ts(b.created_at)}  {b.topic:11s}  {b.model[:20]:20s}  {b.active_count:>4d}/{b.question_count:<4d}"
        )
    return "\n".join(lines)


def format_report(store: SelfTestStore, *, challenge_results: Optional[list[ChallengeResult]] = None) -> str:
    lines: list[str] = ["=== Agent Runtime + Workflow Engine 掌握度报告 ==="]
    lines.append(f"{'主题':34s} {'覆盖':>7s} {'最近答对':>8s} {'累计正确率':>10s} {'状态':>8s}")
    lines.append("-" * 74)

    weak_topics: list[str] = []
    for tm in store.get_topic_mastery():
        coverage = f"{tm.attempted_questions}/{tm.total_questions}"
        latest = f"{tm.latest_correct}/{tm.total_questions}"
        acc = f"{tm.accuracy * 100:5.1f}%" if tm.total_attempts else "   --"
        if tm.attempted_questions == 0:
            state = "未测试"
            weak_topics.append(tm.title)
        elif tm.mastery_rate >= 0.85:
            state = "已掌握"
        elif tm.mastery_rate >= 0.6:
            state = "巩固中"
            weak_topics.append(tm.title)
        else:
            state = "薄弱"
            weak_topics.append(tm.title)
        lines.append(f"{tm.title:34s} {coverage:>7s} {latest:>8s} {acc:>10s} {state:>8s}")

    sessions = store.list_sessions(limit=1)
    total_attempts = store.total_attempts_count()
    active_gen = store.count_active_generated_questions()
    lines.append(f"\n当前有效 AI 生成题: {active_gen} 题 | 累计作答记录: {total_attempts} 条")
    if sessions:
        latest_s = sessions[0]
        lines.append(
            f"最近一次测验: #{latest_s.session_id} ({_fmt_ts(latest_s.started_at)}) "
            f"{latest_s.mode}/{latest_s.topic} {latest_s.correct_count}/{latest_s.answered_count}"
        )

    wrong_qids = store.get_wrong_qids()
    lines.append(f"错题本待重练: {len(wrong_qids)} 题" + (f" ({', '.join(wrong_qids)})" if wrong_qids else ""))

    review_scores = store.get_latest_review_scores()
    full_mastered = sum(1 for s in review_scores.values() if s == 2)
    lines.append(f"工程复盘题自评: 已评 {len(review_scores)}/{len(REVIEW_QUESTIONS)} 题，完全掌握 {full_mastered} 题")

    if challenge_results is not None:
        passed = sum(1 for r in challenge_results if r.status == "PASS")
        lines.append(f"动手编程挑战: 通过 {passed}/{len(challenge_results)} 题")

    if weak_topics:
        lines.append("\n建议优先复习: " + "、".join(weak_topics[:3]))
    else:
        lines.append("\n🎉 当前题库全部主题已达掌握线（≥85%），可运行 `refresh` 生成新题再次检验！")
    return "\n".join(lines)


def _print_challenges(results: list[ChallengeResult]) -> int:
    icon = {"PASS": "✅", "TODO": "📝", "FAIL": "❌"}
    passed = 0
    print("=== 动手编程挑战评测 ===")
    for res in results:
        if res.status == "PASS":
            passed += 1
        print(f"  {icon[res.status]} [{res.cid}] {res.title} -> {res.status}")
        print(f"      文件: {res.file_path}")
        print(f"      结果: {res.message}")
        if res.status != "PASS":
            print(f"      提示: {res.hint}")
    print(f"\n总计通过: {passed}/{len(results)}")
    return 0 if passed == len(results) else 1


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Agent Runtime + Workflow Engine 知识自测工具")
    parser.add_argument("--db", default="data/self_test_history.db", help="自测历史 SQLite 路径")
    sub = parser.add_subparsers(dest="command", required=True)

    p_refresh = sub.add_parser("refresh", help="调用大模型刷新/新增检测题")
    p_refresh.add_argument("--topic", default="all", choices=["all", *TOPICS.keys()])
    p_refresh.add_argument("--count", type=int, default=5, help="本次生成题目数量（1–20）")
    p_refresh.add_argument("--base-url", default=None, help="OpenAI 兼容接口地址（如 https://api.deepseek.com/v1）")
    p_refresh.add_argument("--model", default=None, help="模型名（如 deepseek-chat / gpt-4o-mini / qwen-plus）")
    p_refresh.add_argument("--api-key-env", default=None, help="指定读取 API Key 的环境变量名")
    p_refresh.add_argument("--temperature", type=float, default=0.7)
    p_refresh.add_argument("--timeout", type=float, default=60.0)
    p_refresh.add_argument("--replace-active", action="store_true", help="停用该主题旧的 AI 生成题（历史答题记录仍完整保留）")
    p_refresh.add_argument("--dry-run", action="store_true", help="仅预览生成结果，不写入题库")
    p_refresh.add_argument("--mock", action="store_true", help="使用离线模拟大模型测试流程（无需 API Key）")

    sub.add_parser("batches", help="查看大模型刷新题库批次")

    p_quiz = sub.add_parser("quiz", help="开始客观题测验（单选/多选/判断）")
    p_quiz.add_argument("--topic", default="all", choices=["all", *TOPICS.keys()])
    p_quiz.add_argument("--source", default="all", choices=["all", "builtin", "generated"])
    p_quiz.add_argument("--limit", type=int, default=0, help="抽题数量（0 表示全部）")
    p_quiz.add_argument("--shuffle", action="store_true", help="打乱题目顺序")
    p_quiz.add_argument("--seed", type=int, default=None, help="随机种子")

    sub.add_parser("wrong", help="重练错题本（含内置题与 AI 生成题）")

    p_review = sub.add_parser("review", help="手册 15.2 工程复盘问答题自评")
    p_review.add_argument("--topic", default="all", choices=["all", *TOPICS.keys()])

    p_hist = sub.add_parser("history", help="查看每次答题记录与逐题明细")
    p_hist.add_argument("--limit", type=int, default=20, help="显示最近多少次会话")
    p_hist.add_argument("--session", type=int, default=None, help="查看指定会话 ID 的逐题明细")

    p_ch = sub.add_parser("challenges", help="运行 4 道动手编程挑战自动评测")
    p_ch.add_argument("--verify-solutions", action="store_true", help="验证参考答案是否全部通过")
    p_ch.add_argument("--show-solution", choices=list(SOLUTION_MAP.keys()), help="查看某道挑战的参考实现")

    sub.add_parser("report", help="查看分主题掌握度报告")

    p_web = sub.add_parser("web", help="启动本地 Web 可视化自测页面")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8765)

    args = parser.parse_args(argv)
    store = SelfTestStore(args.db)

    if args.command == "refresh":
        avoid = store.get_recent_prompts(topic=args.topic, limit=25)
        try:
            cfg = None
            if not args.mock:
                cfg = LLMConfig.from_env(
                    base_url=args.base_url,
                    model=args.model,
                    api_key_env=args.api_key_env,
                    timeout_s=args.timeout,
                    temperature=args.temperature,
                )
            model_name, new_qs = generate_questions(
                topic=args.topic,
                count=args.count,
                config=cfg,
                avoid_prompts=avoid,
                mock=args.mock,
            )
        except (LLMConfigError, LLMResponseError, ValueError) as exc:
            print(f"刷新检测题失败：{exc}")
            return 1

        if args.dry_run:
            print(f"=== Dry-Run 预览（model={model_name}，共 {len(new_qs)} 题，未入库）===")
            for idx, q in enumerate(new_qs, start=1):
                print(f"  {idx}. [{q.topic}/{q.qtype}] {q.prompt} -> {''.join(sorted(q.answer))}")
            return 0

        batch_id, saved = store.save_generated_questions(
            new_qs,
            model=model_name,
            replace_active=args.replace_active,
            topic=args.topic,
        )
        print(f"已入库 {len(saved)} 道新检测题（batch_id={batch_id}, model={model_name}）：")
        for sq in saved:
            print(f"  - {sq.question.qid} [{sq.question.topic}/{sq.question.qtype}] {sq.question.prompt}")
        print("\n立即刷刚生成的新题: python3 -m self_test.quiz_cli quiz --source generated")
        return 0

    if args.command == "batches":
        print(format_batches(store))
        return 0

    if args.command == "quiz":
        items = store.list_questions(topic=args.topic, source=args.source)
        if args.shuffle or args.seed is not None:
            rng = random.Random(args.seed)
            rng.shuffle(items)
        if args.limit > 0:
            items = items[: args.limit]
        run_quiz_session(items, store, mode="quiz", topic=args.topic, source=args.source)
        return 0

    if args.command == "wrong":
        wrong_qids = store.get_wrong_qids()
        items = [sq for qid in wrong_qids if (sq := store.get_question_by_qid(qid)) is not None]
        if not items:
            print("错题本为空！太棒了，可以去运行 `refresh` 生成新题或挑战 `challenges`。")
            return 0
        run_quiz_session(items, store, mode="wrong", topic="all", source="mixed")
        return 0

    if args.command == "review":
        run_review_session(args.topic, store)
        return 0

    if args.command == "history":
        print(format_history(store, limit=args.limit, session_id=args.session))
        return 0

    if args.command == "challenges":
        if args.show_solution:
            print(f"=== {args.show_solution} 参考答案 ===")
            for fn in SOLUTION_MAP[args.show_solution]:
                print(inspect.getsource(fn))
            return 0
        results = grade_challenges(use_solutions=args.verify_solutions)
        return _print_challenges(results)

    if args.command == "report":
        ch_results = grade_challenges(use_solutions=False)
        print(format_report(store, challenge_results=ch_results))
        return 0

    if args.command == "web":
        from .web_server import main as web_main

        return web_main(["--host", args.host, "--port", str(args.port), "--db", args.db])

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
