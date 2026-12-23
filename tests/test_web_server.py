import json
import threading
import urllib.error
import urllib.request

import pytest

from self_test.web_server import create_server


@pytest.fixture
def live_server(tmp_path):
    db_path = tmp_path / "web_test.db"
    server = create_server(host="127.0.0.1", port=0, db_path=db_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        yield base
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _get(url: str):
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")


def _post_json(url: str, payload: dict):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_static_assets_and_path_traversal_guard(live_server):
    status, ctype, html = _get(f"{live_server}/")
    assert status == 200
    assert "text/html" in ctype
    assert "Agent Runtime 知识自测台" in html

    status_css, _, css = _get(f"{live_server}/static/styles.css")
    assert status_css == 200 and ".topbar" in css

    status_js, _, js = _get(f"{live_server}/static/app.js")
    assert status_js == 200 and "/api/overview" in js

    with pytest.raises(urllib.error.HTTPError) as exc:
        _get(f"{live_server}/static/../web_server.py")
    assert exc.value.code == 404


def test_full_web_api_flow(live_server):
    # 1. Overview
    _, _, body = _get(f"{live_server}/api/overview")
    overview = json.loads(body)
    assert overview["stats"]["builtin_questions"] == 28
    assert overview["stats"]["challenges_total"] == 4
    assert "api_key" not in overview["llm"]  # 严禁向前端泄露任何密钥

    # 2. Mock LLM refresh (dry-run + persisted)
    _, preview = _post_json(
        f"{live_server}/api/llm/refresh",
        {"topic": "all", "count": 2, "mock": True, "dry_run": True},
    )
    assert preview["dry_run"] is True and preview["count"] == 2

    _, saved = _post_json(
        f"{live_server}/api/llm/refresh",
        {"topic": "all", "count": 2, "mock": True, "dry_run": False},
    )
    assert saved["dry_run"] is False and saved["batch_id"] and saved["count"] == 2
    first_ai_qid = saved["questions"][0]["qid"]
    first_ai_ans = saved["questions"][0]["answer"]

    _, _, batches_raw = _get(f"{live_server}/api/batches")
    assert len(json.loads(batches_raw)["batches"]) == 1

    # 3. Quiz session start -> answer AI question -> finish
    _, _, q_raw = _get(f"{live_server}/api/questions?source=generated")
    q_data = json.loads(q_raw)
    assert q_data["count"] == 2
    assert "answer" not in q_data["questions"][0]  # 测验时不下发答案

    _, sess = _post_json(
        f"{live_server}/api/sessions/start",
        {"mode": "quiz", "topic": "all", "source": "generated", "total_questions": 2},
    )
    sid = sess["session_id"]

    _, graded = _post_json(
        f"{live_server}/api/sessions/{sid}/answer",
        {"qid": first_ai_qid, "answer": first_ai_ans},
    )
    assert graded["is_correct"] is True
    assert graded["answered_count"] == 1

    _, fin = _post_json(f"{live_server}/api/sessions/{sid}/finish", {})
    assert fin["correct_count"] == 1 and fin["accuracy"] == 100.0

    # 4. History list & detail
    _, _, h_raw = _get(f"{live_server}/api/history")
    assert len(json.loads(h_raw)["sessions"]) == 1

    _, _, hd_raw = _get(f"{live_server}/api/history/{sid}")
    hd = json.loads(hd_raw)
    assert len(hd["attempts"]) == 1
    assert hd["attempts"][0]["qid"] == first_ai_qid
    assert hd["attempts"][0]["prompt_snapshot"]

    # 5. Review submit & history
    _, rev = _post_json(
        f"{live_server}/api/review/submit",
        {"topic": "all", "ratings": [{"rid": "RV-01", "score": 2, "note": "从持久化存储恢复"}]},
    )
    assert rev["rated"] == 1 and rev["full_mastered"] == 1
    _, _, rd_raw = _get(f"{live_server}/api/history/{rev['session_id']}")
    assert json.loads(rd_raw)["review_ratings"][0]["note"] == "从持久化存储恢复"

    # 6. Challenges & reference solution
    _, _, ch_raw = _get(f"{live_server}/api/challenges")
    assert json.loads(ch_raw)["total"] == 4
    _, _, ch_sol_raw = _get(f"{live_server}/api/challenges/c1/solution")
    assert "transition_with_guard" in json.loads(ch_sol_raw)["code"]
