"""调用 OpenAI 兼容大模型接口刷新自测题（零外部依赖，基于 Python 标准库 urllib）。

支持任何 OpenAI Chat Completions 兼容服务：
- OpenAI / Azure / LiteLLM
- DeepSeek (`https://api.deepseek.com/v1`)
- 通义千问 DashScope (`https://dashscope.aliyuncs.com/compatible-mode/v1`)
- 硅基流动 / Moonshot / 智谱 / Gemini OpenAI 兼容端点
- 本地 Ollama (`http://localhost:11434/v1`，通常无需真实 API Key)

环境变量（优先于默认值，命令行参数优先于环境变量）：
- `LLM_API_KEY`（或回退读取 `OPENAI_API_KEY`）
- `LLM_BASE_URL`（或回退读取 `OPENAI_BASE_URL`，默认 `https://api.openai.com/v1`）
- `LLM_MODEL`（默认 `gpt-4o-mini`）
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .question_bank import TOPICS, Question

HANDBOOK_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "Agent_Runtime_Workflow_Engine.md"

TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "runtime": ("Agent Runtime", "Execution Loop", "State Manager", "核心模块"),
    "fsm": ("任务状态机", "CAS", "Lease", "Heartbeat", "Fencing Token", "Transactional Outbox"),
    "langgraph": ("LangGraph", "Reducer", "Pregel", "Superstep", "Interrupt", "Command"),
    "checkpoint": ("Checkpoint", "Pending Writes", "Thread", "Durability", "Memory"),
    "temporal": ("Temporal", "Event History", "Replay", "确定性", "Signal", "Timeout"),
    "reliability": ("Idempotency", "幂等", "Retry", "Backoff", "Jitter", "Saga", "架构设计"),
}


class LLMConfigError(RuntimeError):
    """缺少 API Key 或配置错误。"""


class LLMResponseError(RuntimeError):
    """大模型返回内容无法解析或未通过题库结构校验。"""


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    model: str
    api_key: str
    timeout_s: float = 60.0
    temperature: float = 0.7

    @classmethod
    def from_env(
        cls,
        *,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        api_key_env: Optional[str] = None,
        timeout_s: float = 60.0,
        temperature: float = 0.7,
        allow_empty_key: bool = False,
    ) -> "LLMConfig":
        resolved_base = (
            base_url
            or os.getenv("LLM_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        resolved_model = model or os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"

        if api_key_env:
            resolved_key = os.getenv(api_key_env, "")
        else:
            resolved_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or ""

        is_local = "localhost" in resolved_base or "127.0.0.1" in resolved_base
        if not resolved_key and not (allow_empty_key or is_local):
            env_hint = api_key_env or "LLM_API_KEY (或 OPENAI_API_KEY)"
            raise LLMConfigError(
                f"未检测到环境变量 {env_hint}。请先设置环境变量，例如：\n"
                "  export LLM_API_KEY='your-key'\n"
                "  export LLM_BASE_URL='https://api.deepseek.com/v1'\n"
                "  export LLM_MODEL='deepseek-chat'\n"
                "或使用 `--mock` 进行离线模拟测试。"
            )
        return cls(
            base_url=resolved_base,
            model=resolved_model,
            api_key=resolved_key or "local-no-key",
            timeout_s=timeout_s,
            temperature=temperature,
        )


def extract_handbook_excerpt(
    handbook_path: Path = HANDBOOK_DEFAULT_PATH,
    *,
    topic: str = "all",
    max_chars: int = 8000,
) -> str:
    """读取手册内容并按主题截取相关章节作为出题依据，控制 Prompt Token 长度。"""
    if not handbook_path.exists():
        return ""
    text = handbook_path.read_text(encoding="utf-8")
    if topic == "all" or len(text) <= max_chars:
        return text[:max_chars]

    keywords = TOPIC_KEYWORDS.get(topic, ())
    sections = re.split(r"(?m)^(?=## )", text)
    matched = [s for s in sections if any(kw.lower() in s.lower() for kw in keywords)]
    excerpt = "\n\n".join(matched) if matched else text
    return excerpt[:max_chars]


def build_generation_messages(
    *,
    topic: str,
    count: int,
    handbook_excerpt: str,
    avoid_prompts: list[str],
) -> list[dict[str, str]]:
    topic_desc = (
        f"仅限主题 `{topic}`（{TOPICS[topic]}）"
        if topic != "all"
        else "均匀覆盖以下 6 个主题：" + "、".join(f"`{k}`({v})" for k, v in TOPICS.items())
    )
    avoid_block = (
        "\n".join(f"- {p}" for p in avoid_prompts[:20])
        if avoid_prompts
        else "- （暂无）"
    )
    system_prompt = (
        "你是资深的分布式系统与 AI Agent 工程面试官。"
        "请严格基于提供的学习手册内容生成高质量、偏重工程故障场景与概念辨析的检测题。"
        "你必须只输出合法 JSON 对象，不要附加任何解释文字。"
    )
    user_prompt = f"""请生成 {count} 道全新中文检测题，要求：
1. 主题范围：{topic_desc}
2. 题型混合：`single`（单选，4个选项 A-D）、`multi`（多选，4个选项 A-D，至少2个正确答案）、`tf`（判断，选项固定为 `{{"T": "正确", "F": "错误"}}`）。
3. 每道题必须有清晰的 `explanation`（解释为什么对、其他选项错在哪里）和 `reference`（注明对应手册章节）。
4. 不要与以下已有题目重复或高度相似：
{avoid_block}

请严格按如下 JSON Schema 返回：
{{
  "questions": [
    {{
      "topic": "fsm",
      "qtype": "single",
      "prompt": "题干...",
      "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
      "answer": ["C"],
      "explanation": "解析...",
      "reference": "手册 3.4"
    }}
  ]
}}

以下是学习手册参考内容：
---
{handbook_excerpt}
---"""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def call_openai_compatible(config: LLMConfig, messages: list[dict[str, str]]) -> str:
    """调用 OpenAI 兼容 `/chat/completions` 接口，返回 assistant 文本内容。"""
    url = f"{config.base_url}/chat/completions"
    payload = {
        "model": config.model,
        "messages": messages,
        "temperature": config.temperature,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config.api_key}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=config.timeout_s) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise LLMResponseError(f"大模型 API 返回 HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise LLMResponseError(f"无法连接大模型服务 ({config.base_url}): {exc.reason}") from exc

    try:
        parsed = json.loads(body)
        return str(parsed["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise LLMResponseError(f"大模型响应格式异常，无法读取 choices[0].message.content: {body[:300]}") from exc


def extract_json_object(raw_text: str) -> dict:
    """容错提取 JSON 对象（支持 ```json ... ``` 代码块包裹）。"""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMResponseError(f"模型输出不是合法 JSON: {exc}\n原始内容片段: {raw_text[:300]}") from exc
    if not isinstance(obj, dict):
        raise LLMResponseError("模型输出的 JSON 顶层必须是对象")
    return obj


def validate_and_build_questions(
    payload: dict,
    *,
    requested_topic: str = "all",
    existing_prompts: Optional[list[str]] = None,
) -> list[Question]:
    """严格校验模型返回的题目列表，过滤非法或重复题目。"""
    raw_items = payload.get("questions")
    if not isinstance(raw_items, list) or not raw_items:
        raise LLMResponseError("JSON 中缺少非空的 `questions` 数组")

    seen_prompts = {p.strip() for p in (existing_prompts or [])}
    valid: list[Question] = []
    errors: list[str] = []

    for idx, item in enumerate(raw_items, start=1):
        if not isinstance(item, dict):
            errors.append(f"#{idx}: 非对象")
            continue
        topic = str(item.get("topic", "")).strip()
        if topic not in TOPICS:
            if requested_topic != "all":
                topic = requested_topic
            else:
                errors.append(f"#{idx}: 非法 topic={topic!r}")
                continue
        qtype = str(item.get("qtype", "")).strip().lower()
        if qtype not in {"single", "multi", "tf"}:
            errors.append(f"#{idx}: 非法 qtype={qtype!r}")
            continue
        prompt = str(item.get("prompt", "")).strip()
        if len(prompt) < 6:
            errors.append(f"#{idx}: prompt 过短")
            continue
        if prompt in seen_prompts:
            errors.append(f"#{idx}: 与已有题目重复")
            continue

        raw_options = item.get("options")
        if not isinstance(raw_options, dict) or len(raw_options) < 2:
            errors.append(f"#{idx}: options 非法")
            continue
        options = {str(k).strip().upper(): str(v).strip() for k, v in raw_options.items()}
        if qtype == "tf" and not {"T", "F"}.issubset(options.keys()):
            options = {"T": "正确", "F": "错误"}

        raw_ans = item.get("answer")
        if isinstance(raw_ans, list):
            ans_set = frozenset(str(a).strip().upper() for a in raw_ans if str(a).strip())
        elif isinstance(raw_ans, str):
            cleaned = raw_ans.strip().upper().replace(" ", "").replace(",", "")
            ans_set = frozenset(cleaned)
        else:
            errors.append(f"#{idx}: answer 格式非法")
            continue

        if not ans_set or not ans_set.issubset(set(options.keys())):
            errors.append(f"#{idx}: answer={sorted(ans_set)} 不在 options={sorted(options.keys())} 中")
            continue
        if qtype in {"single", "tf"} and len(ans_set) != 1:
            errors.append(f"#{idx}: {qtype} 题必须恰好有 1 个正确答案")
            continue
        if qtype == "multi" and len(ans_set) < 2:
            errors.append(f"#{idx}: multi 题至少需要 2 个正确答案")
            continue

        explanation = str(item.get("explanation", "")).strip()
        reference = str(item.get("reference", "手册")).strip() or "手册"
        if not explanation:
            errors.append(f"#{idx}: 缺少 explanation")
            continue

        seen_prompts.add(prompt)
        valid.append(
            Question(
                qid="AI-PENDING",
                topic=topic,
                qtype=qtype,
                prompt=prompt,
                options=options,
                answer=ans_set,
                explanation=explanation,
                reference=reference,
            )
        )

    if not valid:
        raise LLMResponseError("大模型返回的所有题目均未通过校验: " + "; ".join(errors))
    return valid


def _mock_llm_response(topic: str, count: int, avoid_prompts: Optional[list[str]] = None) -> str:
    """离线演示/测试用的模拟大模型输出（无需 API Key 或联网）。"""
    all_topics = list(TOPICS.keys())
    avoid_set = {p.strip() for p in (avoid_prompts or [])}
    templates = [
        (
            "fsm",
            "single",
            "【AI模拟】当 Worker A 在执行节点时突然卡死，租约过期后 Worker B 接管任务并完成了写入。随后 Worker A 恢复并尝试提交结果，系统应依靠什么拒绝 Worker A？",
            {"A": "更大的线程池", "B": "单调递增的 Fencing Token 校验", "C": "前端刷新页面", "D": "删除 Checkpoint"},
            ["B"],
            "旧 Worker 持有的 Fencing Token 小于数据库中当前值，条件 UPDATE 影响行数为 0，从而防止覆盖新结果。",
            "手册 3.4 | phase1_runtime/task_queue.py",
        ),
        (
            "checkpoint",
            "tf",
            "【AI模拟】判断：将 LangGraph 的 Checkpoint 设置为 `MemorySaver` 后，杀死 Python 进程再重启仍能恢复之前的 `thread_id` 状态。",
            {"T": "正确", "F": "错误"},
            ["F"],
            "`MemorySaver` 仅保存在进程内存中，跨进程恢复必须使用 SQLite 或 PostgreSQL 等持久化 Checkpointer。",
            "手册 5.5 | phase2_langgraph/03_checkpoint_and_history.py",
        ),
        (
            "temporal",
            "single",
            "【AI模拟】一个持续 1 年的 Temporal Workflow 每天调度一次任务，为了防止 Event History 无限膨胀影响 Replay 性能，应使用什么机制？",
            {"A": "Continue-As-New", "B": "无限增大超时", "C": "把 LLM 调用放进 Workflow", "D": "关闭 Persistence"},
            ["A"],
            "`Continue-As-New` 会携带必要业务状态开启一个全新的 Run，从而安全截断历史事件长度。",
            "手册 6.3",
        ),
        (
            "langgraph",
            "multi",
            "【AI模拟】多选：关于 LangGraph 并行节点与 `interrupt()` 的工程实践，以下哪些做法正确？",
            {
                "A": "并行节点写入同一个日志列表时使用 `Annotated[list[str], operator.add]`",
                "B": "把 `send_email()` 放在 `interrupt()` 之前以节省节点数",
                "C": "审批恢复后先重新校验外部最新业务状态再执行幂等写入",
                "D": "用 `max_iterations` 限制评估修订循环次数",
            },
            ["A", "C", "D"],
            "B 是典型反例：恢复时被中断节点会从开头重跑导致重复发邮件。",
            "手册 4.3, 5.8",
        ),
        (
            "reliability",
            "single",
            "【AI模拟】外部支付/写入 API 发生网络超时，调用方无法确认请求是否已经在服务端成功执行。此时最正确的处理策略是？",
            {"A": "立即当成失败回滚并换一个新 ID 重试", "B": "视为“结果未知”，携带原稳定幂等键重试或先查询实际状态", "C": "直接跳过这一步", "D": "重启整个数据库"},
            ["B"],
            "超时不等于未执行；更换新 ID 会导致重复副作用，应视为未知结果并用原幂等键核查或安全重试。",
            "手册 8.1",
        ),
        (
            "runtime",
            "single",
            "【AI模拟】在 `Agent Runtime` 核心模块中，哪一个模块专门负责决定“下一步进入哪个节点或工具”？",
            {"A": "Router", "B": "Object Storage", "C": "Vector DB", "D": "Fencing Token"},
            ["A"],
            "Router 根据当前状态与 LLM 决策结果选择下一执行节点。",
            "手册 2.2",
        ),
    ]
    candidates = [tpl for tpl in templates if tpl[2] not in avoid_set]
    pool = candidates if candidates else templates
    chosen = []
    for i in range(count):
        base = pool[i % len(pool)]
        t = topic if topic != "all" else base[0]
        if t not in all_topics:
            t = base[0]
        prompt = base[2]
        round_num = i // len(pool) + 1
        while prompt in avoid_set or any(c["prompt"] == prompt for c in chosen):
            prompt = f"{base[2]}（变式 {round_num}）"
            round_num += 1
        chosen.append(
            {
                "topic": t,
                "qtype": base[1],
                "prompt": prompt,
                "options": base[3],
                "answer": base[4],
                "explanation": base[5],
                "reference": base[6],
            }
        )
    return json.dumps({"questions": chosen}, ensure_ascii=False)


def generate_questions(
    *,
    topic: str = "all",
    count: int = 5,
    config: Optional[LLMConfig] = None,
    avoid_prompts: Optional[list[str]] = None,
    handbook_path: Path = HANDBOOK_DEFAULT_PATH,
    mock: bool = False,
    completion_fn: Optional[Callable[[LLMConfig, list[dict[str, str]]], str]] = None,
) -> tuple[str, list[Question]]:
    """生成并校验一批新题目，返回 `(model_name, questions)`。"""
    if count < 1 or count > 20:
        raise ValueError("count 必须在 1 到 20 之间")
    if topic != "all" and topic not in TOPICS:
        raise ValueError(f"未知主题 {topic!r}")

    if mock:
        raw_text = _mock_llm_response(topic, count, avoid_prompts=avoid_prompts)
        model_name = "mock-llm"
    else:
        cfg = config or LLMConfig.from_env()
        excerpt = extract_handbook_excerpt(handbook_path, topic=topic)
        messages = build_generation_messages(
            topic=topic,
            count=count,
            handbook_excerpt=excerpt,
            avoid_prompts=avoid_prompts or [],
        )
        caller = completion_fn or call_openai_compatible
        raw_text = caller(cfg, messages)
        model_name = cfg.model

    payload = extract_json_object(raw_text)
    questions = validate_and_build_questions(
        payload,
        requested_topic=topic,
        existing_prompts=avoid_prompts,
    )
    return model_name, questions
