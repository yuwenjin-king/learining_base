# 个人知识管家 Agent

## 项目选题

一个可以管理个人笔记、文档，并回答相关问题的 Agent。

## 核心功能

1. 上传文档（Markdown / TXT / PDF）。
2. 对文档进行分块、 Embedding、向量存储。
3. 用户可以用自然语言查询知识库。
4. Agent 能判断是否需要查文档，还是直接聊天。
5. 支持多轮对话和来源引用。

## 架构图

```
用户输入
  │
  ▼
[意图分类 Agent]
  │
  ├─→ 闲聊 ──→ [聊天 Agent]
  │
  └─→ 知识查询 ──→ [RAG Agent]
           │
           ▼
      [向量检索]
           │
           ▼
      [答案生成 + 来源标注]
```

## 数据流

1. `app.py` 接收用户输入。
2. `orchestrator.py` 决定调用哪个 Agent。
3. `agents/chat_agent.py` 或 `agents/rag_agent.py` 处理请求。
4. `tools/vector_store.py` 提供检索能力。
5. `tools/llm_client.py` 封装 LLM 调用和 Tracing。

## 评估

见 `tests/eval_dataset.json`。
