# 个人知识管家 Agent

## 快速开始

```bash
# 在项目根目录运行
python project/app.py
```

## 运行端到端测试

```bash
python project/tests/test_end_to_end.py
```

## Docker 部署

```bash
docker build -t knowledge-agent -f project/Dockerfile .
docker run -it knowledge-agent
```

## 项目结构

```
project/
├── prd.md              # 产品需求文档
├── main.py             # 主控 Orchestrator
├── app.py              # CLI 入口
├── agents/             # Agent 实现
├── tools/              # 工具实现
├── tests/              # 测试与评估数据
├── Dockerfile
└── README.md
```

## 生产化替换

1. 在 `project/tools/llm_client.py` 中接入真实 LLM API。
2. 在 `project/tools/vector_store.py` 中接入真实向量数据库和 Embedding 模型。
3. 增加环境变量配置和日志收集。
