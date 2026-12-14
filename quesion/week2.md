第一周：Agent 核心基石 —— 从 Function Calling 到 ReAct
第一周的目标是理解大模型是如何“采取行动”的，这是所有复杂 Agent 的基础。
天数	学习内容	实操任务
Day 1	LLM API 基础与提示词工程进阶（System Prompt 结构化设计）。	使用 Python 调用大模型 API，编写结构化的指令。
Day 2	Function Calling (函数调用) 原理。理解模型如何解析参数并请求执行外部工具。	编写 2-3 个基础的 Python 函数（如查天气、计算器），并让大模型成功调用。
Day 3	Function Calling 进阶：处理多轮工具调用与异常反馈。	模拟工具执行失败的场景，让大模型根据错误信息重新调整参数并再次调用。
Day 4	ReAct (Reasoning + Acting) 框架 解析。理解“思考-行动-观察”的循环机制。	不依赖高级框架，纯手写一个简单的 ReAct 循环脚本。
Day 5	引入单一 Agent 框架（如 LangChain 的基础 Agent 模块）。	使用框架重写 Day 4 的代码，体会封装带来的便利。
Day 6	Agent 的记忆机制（Short-term vs Long-term Memory）。	为你的 Agent 加上历史对话记录支持，使其能联系上下文调用工具。
Day 7	阶段复盘：总结这周踩过的坑。	构思下周复杂问答系统的核心业务逻辑和所需工具。