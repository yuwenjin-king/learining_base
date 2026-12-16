# AI Engineering 学习笔记：LLM 原理与工程实践

> 基于用户提供的《AI Engineering in Five Pages》页面整理。当前上传的 5
> 张图片内容相同，均为第 1
> 页，因此原始资料部分以该页为基础；其余章节属于知识扩展，不应视为原文内容。

## 目录

1.  [LLM 基础知识体系](#一llm-基础知识体系)
2.  [LLM 的本质：预测下一个 Token](#二llm-的本质预测下一个-token)
3.  [Transformer 架构](#三transformer-架构)
4.  [Sampling：模型如何生成答案](#四sampling模型如何生成答案)
5.  [Context Window：上下文窗口](#五context-window上下文窗口)
6.  [LLM Inference：模型推理](#六llm-inference模型推理)
7.  [KV Cache：推理性能优化](#七kv-cache推理性能优化)
8.  [Hallucination：模型幻觉](#八hallucination模型幻觉)
9.  [RAG：检索增强生成](#九rag检索增强生成)
10. [从 LLM 到 AI Agent](#十从-llm-到-ai-agent)
11. [成熟 AI 工程师的知识体系](#十一成熟-ai-工程师的知识体系)
12. [推荐 GitHub 项目](#十二推荐-github-项目学习路线)
13. [30 天学习与实践计划](#十三30-天学习与实践计划)
14. [综合实战：GitHub
    项目知识学习系统](#十四综合实战github-项目知识学习系统)
15. [核心知识总结](#十五核心知识总结)

------------------------------------------------------------------------

## 一、LLM 基础知识体系

从 AI 工程师的视角看，LLM 应用开发可以分成以下几个层次：

  核心模块         解决的问题
  ---------------- ------------------------------
  Token            模型如何表示文本
  Transformer      模型如何处理上下文
  Attention        如何建立信息之间的关联
  Sampling         如何选择下一个 Token
  Context Window   模型能够处理多少信息
  KV Cache         如何加速自回归推理
  Hallucination    为什么模型会生成错误信息
  RAG              如何引入外部知识
  Agent            如何让模型调用工具、完成任务
  Evals            如何衡量 AI 系统的质量

## 二、LLM 的本质：预测下一个 Token

### 2.1 什么是 LLM？

LLM（Large Language
Model，大语言模型）通过大量数据训练，学习语言及其他数据中的统计规律、语义关系和知识表示。

对于 GPT 类自回归模型，其核心生成机制是：根据已有的 Token
序列，预测下一个 Token 的概率分布，并不断重复这一过程。

数学表达：

\[
P(x_1,`\ldots`{=tex},x_n)=`\prod`{=tex}*{t=1}\^{n}P(x_t`\mid `{=tex}x*{\<t})
\]

例如输入：

``` text
The sky is
```

模型会为下一个 Token 计算概率分布，例如 `blue`、`clear`、`dark`
等候选项。选出一个 Token 后，再将其加入已有序列，继续预测下一个
Token，直到生成结束标记或达到输出限制。

### 2.2 什么是 Token？

Token
是模型处理文本的基本单位，可以是一个完整单词、子词、标点符号、字符或字节片段。

例如：

``` text
The sky is beautiful.
```

可能被切分为：

``` text
["The", " sky", " is", " beautiful", "."]
```

代码也会被切分为 Token。实际分词结果取决于具体模型使用的 Tokenizer。

常见分词算法：

  算法             说明
  ---------------- --------------------------------------
  BPE              Byte Pair Encoding，迭代合并高频片段
  WordPiece        根据语料统计构建子词词表
  Unigram          基于概率模型选择子词组合
  Byte-level BPE   基于字节进行编码和合并

相关工具与项目：

-   [tiktoken](https://github.com/openai/tiktoken)：Token 编码及计数。
-   [SentencePiece](https://github.com/google/sentencepiece)：通用分词工具。
-   [Hugging Face
    Tokenizers](https://github.com/huggingface/tokenizers)：高性能分词库。

### 2.3 Token 的工程意义

Token 不只是模型原理中的概念，还直接影响 AI 应用的成本和性能。

  维度         影响
  ------------ ----------------------
  Cost         API 调用费用
  Latency      模型响应延迟
  Context      上下文容量限制
  Throughput   单位时间处理能力
  Memory       推理过程中的显存占用

API 成本简化计算公式：

\[ Cost=`\frac{T_{in}P_{in}+T_{out}P_{out}}{10^6}`{=tex} \]

其中：

-   (T\_{in})：输入 Token 数。
-   (T\_{out})：输出 Token 数。
-   (P\_{in})：每百万输入 Token 的价格。
-   (P\_{out})：每百万输出 Token 的价格。

实际计费还可能包含缓存 Token、推理
Token、工具调用等项目，应以具体模型服务商的计费规则为准。

------------------------------------------------------------------------

## 三、Transformer 架构

### 3.1 什么是 Transformer？

Transformer 是 Google 在 2017 年论文 [Attention Is All You
Need](https://arxiv.org/abs/1706.03762)
中提出的一种神经网络架构。它通过注意力机制建立序列中不同位置之间的信息关联，是现代主流大语言模型的基础架构之一。

GPT 类模型通常采用 Decoder-only Transformer。一个简化的结构如下：

``` text
输入 Token IDs
      |
Token Embedding + 位置信息
      |
Masked Self-Attention
      |
Normalization + Residual
      |
Feed Forward Network
      |
Normalization + Residual
      |
    ... × N
      |
Linear / LM Head
      |
Softmax / Sampling
      |
输出 Token
```

不同模型在归一化、残差连接、位置编码及注意力实现上可能有所不同。

### 3.2 Transformer 的核心组件

  组件                         作用
  ---------------------------- --------------------------
  Embedding                    将 Token ID 转换为向量
  Positional Encoding / RoPE   提供序列位置信息
  Self-Attention               聚合上下文信息
  Multi-Head Attention         从多个表示子空间学习关联
  FFN / MLP                    对特征进行非线性变换
  Residual Connection          改善深层网络的信息传递
  LayerNorm / RMSNorm          稳定数值分布
  LM Head                      将隐藏状态映射为词表分数

### 3.3 Attention 注意力机制

例如：

``` text
The bank of the river
```

`bank` 既可以表示银行，也可以表示河岸。模型可以利用上下文信息理解这里的
`bank` 更可能表示河岸。

Attention 的核心公式：

\[
Attention(Q,K,V)=softmax`\left`{=tex}(`\frac{QK^T}{\sqrt{d_k}}`{=tex}+M`\right`{=tex})V
\]

  参数         含义
  ------------ ---------------------------
  Query（Q）   当前 Token 需要查询的信息
  Key（K）     用于计算匹配程度的表示
  Value（V）   被加权聚合的信息
  Mask（M）    限制哪些位置可以被关注

**重要补充：** 并不是所有 Transformer 中的 Token 都能看到其他所有
Token。GPT 类自回归模型采用因果注意力（Causal
Attention），当前位置只能关注自身和之前的位置，不能提前看到未来 Token。

### 3.4 Attention 的性能瓶颈

标准全量 Attention
的计算复杂度随序列长度呈平方增长。固定隐藏维度时，可近似理解为：

\[ O(n\^2) \]

上下文长度翻倍时，标准注意力矩阵相关计算量约变为原来的四倍。

常见优化技术：

  技术                       优化方向
  -------------------------- -----------------------------------
  FlashAttention             减少显存读写和中间矩阵开销
  Sliding Window Attention   限制局部注意力范围
  Sparse Attention           减少需要计算的注意力连接
  MQA                        多个 Query Head 共享一组 K/V Head
  GQA                        多组 Query Head 分组共享 K/V Head
  MLA                        压缩注意力相关的潜在表示

参考项目：[FlashAttention](https://github.com/Dao-AILab/flash-attention)。

------------------------------------------------------------------------

## 四、Sampling：模型如何生成答案

模型首先生成
Logits（未归一化分数），再将其转换为概率分布，最后通过解码策略选择
Token。

### 4.1 Temperature 温度

\[ P_i=`\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}`{=tex} \]

其中 (z_i) 是候选 Token 的 Logit，(T) 是温度参数。

-   温度较低：概率分布通常更集中，输出倾向于稳定。
-   温度较高：概率分布通常更平坦，输出可能更加多样。
-   温度并不直接衡量答案正确率。

### 4.2 常见解码策略

  策略                 原理
  -------------------- -----------------------------------
  Greedy Decoding      每次选择概率最高的 Token
  Temperature          调整概率分布的集中程度
  Top-K                仅从概率最高的 K 个候选项中采样
  Top-P                从累计概率达到 P 的候选集合中采样
  Beam Search          保留多个候选序列进行搜索
  Repetition Penalty   对重复生成进行惩罚

### 4.3 不同业务场景的参数选择

以下数值只是实验起点，具体效果取决于模型和任务：

  场景           Temperature 参考值
  ------------ --------------------
  信息抽取                   0--0.2
  SQL 生成                   0--0.2
  代码生成                   0--0.3
  知识库问答                 0--0.3
  智能客服                 0.2--0.5
  内容创作                 0.7--1.0
  创意发散                 0.8--1.2

低温度不等于高准确率，Temperature 为 0
也不保证完全可复现。模型版本、推理后端和并行计算等因素同样可能影响输出。生产环境应通过评估数据集确定参数。

------------------------------------------------------------------------

## 五、Context Window：上下文窗口

### 5.1 什么是上下文窗口？

上下文窗口是模型单次推理能够处理的 Token
容量，可以将它理解为模型的工作记忆。

一次请求的上下文可能包括：

-   System Prompt。
-   历史对话。
-   用户当前问题。
-   RAG 检索到的知识。
-   工具定义与工具返回结果。
-   预留的模型输出空间。

上下文容量需要在输入与输出之间合理分配。具体限制和计数方式取决于模型服务。

### 5.2 Context 不等于 Memory

  类型                   含义                   生命周期
  ---------------------- ---------------------- ----------------
  Context Window         当前推理可见的信息     当前推理
  Conversation History   历史对话记录           会话级
  Working Memory         当前任务状态           任务级
  Long-term Memory       长期保存的知识和偏好   跨会话
  Model Weights          训练形成的参数化知识   模型版本级
  KV Cache               推理中的中间状态缓存   推理或缓存周期

LLM 通常不会在每次普通 API
调用后自动更新模型权重。应用可以通过数据库、会话状态和检索系统实现跨会话记忆。

### 5.3 长上下文存在的问题

  问题                 说明
  -------------------- ------------------------------------------
  Lost in the Middle   位于长上下文中间的信息可能难以被有效利用
  Context Pollution    无关内容干扰模型判断
  Context Overflow     超出上下文容量
  Context Cost         输入 Token 成本增加
  Context Latency      Prefill 耗时增加
  Prompt Injection     外部内容可能包含恶意指令

相关论文：[Lost in the Middle: How Language Models Use Long
Contexts](https://arxiv.org/abs/2307.03172)。

### 5.4 Context Engineering 上下文工程

Prompt Engineering 主要关注如何编写指令；Context Engineering
更关注如何在正确的时间，将正确的信息提供给模型。

常见信息来源：

-   用户目标。
-   历史对话。
-   长期记忆。
-   检索知识。
-   工具结果。
-   业务规则。

Context Builder 负责：

1.  信息筛选。
2.  相关性排序。
3.  上下文压缩。
4.  权限校验。
5.  Token Budget 控制。
6.  冲突信息处理。

常见工程策略包括滑动窗口、历史对话摘要、按需检索、上下文压缩、工具结果裁剪和结构化任务状态管理。

------------------------------------------------------------------------

## 六、LLM Inference：模型推理

### 6.1 Prefill 与 Decode

LLM 推理通常可以分为两个阶段。

**Prefill（预填充）**

-   处理输入 Token 序列。
-   对输入序列进行模型计算。
-   生成并缓存各层 Attention 所需的 K/V 状态。
-   通常具有较高的并行度。

**Decode（解码）**

-   基于已有上下文逐步生成新 Token。
-   复用历史 KV Cache。
-   单条序列通常按 Token 自回归生成。
-   性能常受到显存带宽和调度影响。

  对比维度   Prefill                Decode
  ---------- ---------------------- ----------------------------
  处理对象   输入 Token             新生成的 Token
  并行程度   较高                   单序列通常逐步生成
  常见瓶颈   计算能力               显存带宽
  主要指标   TTFT                   TPOT、TPS
  优化方式   前缀缓存、分块预填充   KV Cache、批处理、推测解码

### 6.2 推理性能指标

  指标          全称                    含义
  ------------- ----------------------- -------------------------------
  TTFT          Time To First Token     首个 Token 的响应时间
  TPOT          Time Per Output Token   平均输出 Token 耗时
  ITL           Inter-Token Latency     相邻输出 Token 的时间间隔
  TPS           Tokens Per Second       每秒生成或处理的 Token 数
  E2E Latency   End-to-End Latency      请求的完整耗时
  Throughput    系统吞吐量              单位时间完成的请求或 Token 数
  P95 / P99     Percentile Latency      尾部请求延迟

示例：假设一次请求的 TTFT 为 800ms，之后每个 Token 平均耗时
25ms，总共输出 200 个 Token。

若将 TTFT 视为首个 Token 的时间，并按 199 个后续 Token
间隔计算，则总耗时约为：

\[ 0.8 + 199 `\times 0.025`{=tex} = 5.775 `\text{ 秒}`{=tex} \]

------------------------------------------------------------------------

## 七、KV Cache：推理性能优化

### 7.1 为什么需要 KV Cache？

在自回归生成过程中，历史 Token 对应的 Key 和 Value
在常规因果注意力下可以被复用。

如果不缓存，每次生成新 Token 都可能需要重复处理大量历史计算。KV Cache
将历史 K/V 保存下来，后续生成时复用，从而减少重复计算。

需要注意：新 Token 仍然需要通过 Attention 读取相关历史
K/V；并不是有了缓存之后就不再处理历史信息。

### 7.2 KV Cache 显存计算

对于常规 Transformer 注意力结构，KV Cache 显存可以近似计算为：

\[ M\_{KV}=2BLTH\_{kv}D_hS \]

其中：

  参数   含义
  ------ -----------------------
  2      Key 和 Value 两组数据
  B      Batch Size
  L      Transformer 层数
  T      缓存序列长度
  Hkv    KV Head 数量
  Dh     Head Dimension
  S      每个元素占用的字节数

例如，假设：

-   层数 (L=32)
-   KV Heads (H\_{kv}=8)
-   Head Dimension (D_h=128)
-   序列长度 (T=8192)
-   Batch Size (B=1)
-   FP16/BF16，每个元素 2 字节

则理论 KV Cache 占用约为：

\[
2`\times32`{=tex}`\times8192`{=tex}`\times8`{=tex}`\times128`{=tex}`\times2`{=tex}
=1,073,741,824`\text{ bytes}`{=tex} \]

约为 1 GiB。该估算不包含模型权重、激活值、量化元数据及其他运行时开销。

### 7.3 常见推理优化技术

  技术                   解决的问题
  ---------------------- ------------------------------
  KV Cache               避免重复计算历史 K/V
  PagedAttention         改善 KV Cache 内存分配
  Prefix Caching         复用相同前缀的推理结果
  Continuous Batching    提升多请求并发吞吐量
  Speculative Decoding   加速 Token 生成
  Quantization           减少模型权重或缓存的显存占用
  Tensor Parallelism     将模型计算分布到多个设备
  Chunked Prefill        改善长输入与解码请求的调度

### 7.4 值得学习的推理框架

  -------------------------------------------------------------------------------------------------
  项目                                                          学习重点
  ------------------------------------------------------------- -----------------------------------
  [vLLM](https://github.com/vllm-project/vllm)                  PagedAttention、推理调度

  [SGLang](https://github.com/sgl-project/sglang)               高性能推理、前缀复用

  [llama.cpp](https://github.com/ggml-org/llama.cpp)            本地推理、量化

  [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)        GPU 推理优化

  [Transformers](https://github.com/huggingface/transformers)   模型加载、生成机制
  -------------------------------------------------------------------------------------------------

------------------------------------------------------------------------

## 八、Hallucination：模型幻觉

### 8.1 为什么 LLM 会产生幻觉？

LLM
的生成目标与事实验证并不完全相同。模型可以生成语法正确、逻辑连贯，但与事实不符的内容。

常见原因：

-   训练数据不足或存在噪声。
-   知识过时。
-   上下文信息缺失。
-   问题存在歧义。
-   检索结果不准确。
-   多步骤任务中的错误累积。

### 8.2 幻觉的常见类型

  类型         示例
  ------------ ----------------------------
  事实幻觉     编造不存在的历史事件
  引用幻觉     编造论文、文献或链接
  代码幻觉     使用不存在的 API
  数值幻觉     生成错误的计算结果
  上下文幻觉   回答与提供的文档不一致
  工具幻觉     声称完成了实际未执行的操作

### 8.3 如何降低幻觉？

  解决方案            工程作用
  ------------------- ------------------------------------
  RAG                 引入可信外部知识
  Tool Calling        查询数据库、执行计算、获取真实状态
  Structured Output   限制输出结构
  Schema Validation   校验数据格式和类型
  Grounding           将结论与证据关联
  Verification        检查事实、业务规则和执行结果
  Human-in-the-loop   对高风险任务进行人工审核
  Abstention          证据不足时允许模型拒答

结构化输出只能提高格式可靠性，不能保证事实正确。RAG
也不能完全消除幻觉，因此仍然需要验证机制。

------------------------------------------------------------------------

## 九、RAG：检索增强生成

RAG（Retrieval-Augmented
Generation）是在模型生成答案前，检索相关外部知识，并将其加入上下文的技术。

### 9.1 RAG 系统架构

**离线索引流程：**

``` text
文档 / 代码 / 数据
       |
   解析与清洗
       |
   Chunking 文本切分
       |
    Embedding
       |
向量库 / 搜索索引
```

**在线检索流程：**

``` text
用户问题
   |
Query Processing
   |
Hybrid Retrieval
   |
Rerank 重排序
   |
Context Builder
   |
LLM Generation
   |
答案 + 来源引用
```

### 9.2 RAG 的核心技术

  模块         技术选型示例
  ------------ -----------------------------
  文档解析     Unstructured、Docling
  Embedding    BGE、E5
  向量数据库   Qdrant、Milvus、pgvector
  全文检索     Elasticsearch、BM25
  混合检索     Dense + Sparse Retrieval
  重排序       Cross-Encoder、BGE Reranker
  编排框架     LlamaIndex、LangChain
  评估         Ragas、DeepEval

### 9.3 Prompt、RAG 与 Fine-tuning 的区别

  维度           Prompt     RAG          Fine-tuning
  -------------- ---------- ------------ --------------------
  修改模型权重   否         否           是
  引入实时知识   少量       适合         不适合频繁更新
  改善输出行为   可以       间接         适合
  开发成本       较低       中等         较高
  知识更新       修改指令   更新索引     可能需要重新训练
  典型场景       简单任务   企业知识库   特定任务或输出风格

一般工程选型顺序是：先验证 Prompt 能否解决问题，再考虑
RAG、工具调用，最后根据评估结果决定是否需要微调。

------------------------------------------------------------------------

## 十、从 LLM 到 AI Agent

LLM 是模型能力，而 Agent 是围绕模型构建的任务执行系统。

一个 Agent
通常包含模型、工具、任务状态、上下文管理、执行控制和反馈验证等组件。

### 10.1 Agent 核心组件

  组件              职责
  ----------------- ------------------------------
  LLM               分析任务、生成决策、选择工具
  Orchestrator      任务编排、执行循环、终止控制
  Tools / MCP       调用外部系统和能力
  Memory            保存任务状态及长期信息
  RAG               检索外部知识
  Context Builder   组织当前推理所需信息
  Verification      验证执行结果
  State Store       保存任务状态和执行进度

### 10.2 AI Agent 与传统后端系统

  传统后端             AI Agent 系统
  -------------------- --------------------------
  确定性业务逻辑       概率性模型决策
  固定执行路径         动态任务路径
  REST / RPC           Tool Calling / MCP
  Session / Database   Context / Memory / State
  单元测试             单元测试 + Evals
  日志与链路追踪       LLM Trace + Tool Trace
  CPU、内存监控        Token、延迟、成本监控
  异常处理             异常处理 + 模型输出验证

开发 Agent
并不意味着放弃传统软件工程能力，而是在原有能力基础上增加对模型不确定性的管理。

### 10.3 Agent 生产环境需要关注的问题

  能力       具体要求
  ---------- ---------------------------------
  状态管理   任务持久化、断点恢复
  工具管理   参数校验、超时、权限控制
  执行控制   最大步骤数、终止条件
  可靠性     重试、幂等、降级、熔断
  安全性     Prompt Injection 防护、数据隔离
  成本控制   Token Budget、模型路由
  可观测性   Trace、日志、指标
  人工干预   高风险操作审批
  质量评估   任务成功率、工具调用准确率

------------------------------------------------------------------------

## 十一、成熟 AI 工程师的知识体系

可以将 AI Engineer 的学习体系划分为七层：

  层级   能力方向                 核心知识
  ------ ------------------------ -------------------------------------------
  L1     Foundation               Python、后端工程、ML、Transformer
  L2     LLM Inference            Sampling、KV Cache、Quantization、Serving
  L3     LLM Application          Prompt、Context、Structured Output
  L4     Knowledge Engineering    Embedding、RAG、Retrieval、Rerank
  L5     Agent Engineering        Tools、MCP、Memory、Workflow、State
  L6     Production Engineering   部署、安全、可观测性、Evals、LLMOps
  L7     AI System Design         系统架构、业务设计、技术选型、成本收益

能力成长参考：

  阶段     应达到的水平
  -------- ----------------------------------------
  初级     能调用模型 API，完成基础 AI 应用
  中级     能独立开发 RAG、Agent 和工具调用系统
  高级     能解决可靠性、性能、成本及评估问题
  资深     能设计生产级 AI 系统并持续优化业务指标
  架构师   能统筹模型、数据、基础设施与业务架构

成熟的 AI 工程师，不只是能够使用
LLM，而是能够将不确定的模型能力封装为可靠、可维护、可评估的工程系统。

------------------------------------------------------------------------

## 十二、推荐 GitHub 项目学习路线

不建议一开始就学习复杂的 Multi-Agent
框架。可以从模型原理出发，逐步深入推理框架、RAG 和 Agent 系统。

  ------------------------------------------------------------------------------------------------------------------
                          顺序 GitHub 项目                                                   学习目标
  ---------------------------- ------------------------------------------------------------- -----------------------
                            01 [minbpe](https://github.com/karpathy/minbpe)                  手写 Tokenizer

                            02 [nanoGPT](https://github.com/karpathy/nanoGPT)                理解 GPT 核心实现

                            03 [llm.c](https://github.com/karpathy/llm.c)                    理解底层模型计算

                            04 [Transformers](https://github.com/huggingface/transformers)   模型加载与生成

                            05 [llama.cpp](https://github.com/ggml-org/llama.cpp)            本地推理与量化

                            06 [vLLM](https://github.com/vllm-project/vllm)                  高性能推理服务

                            07 [LlamaIndex](https://github.com/run-llama/llama_index)        RAG 知识系统

                            08 [LangGraph](https://github.com/langchain-ai/langgraph)        有状态 Agent 编排

                            09 [OpenAI Agents                                                Agent、工具及任务编排
                               SDK](https://github.com/openai/openai-agents-python)          

                            10 [Ragas](https://github.com/explodinggradients/ragas)          RAG 与 LLM 评估

                            11 [Langfuse](https://github.com/langfuse/langfuse)              AI 应用可观测性
  ------------------------------------------------------------------------------------------------------------------

以上为学习选型参考，未实时核查各仓库的最新维护状态。

------------------------------------------------------------------------

## 十三、30 天学习与实践计划

以具备一定后端开发基础为前提，建议每天投入 2--3
小时，通过源码阅读和实际开发建立知识体系。

  ---------------------------------------------------------------------------
  时间                    学习主题                实践任务
  ----------------------- ----------------------- ---------------------------
  Day 01--02              Token 与 Tokenizer      实现一个简化 BPE 分词器

  Day 03--04              Embedding 与 Attention  使用 PyTorch 实现
                                                  Self-Attention

  Day 05--07              Transformer 与 GPT      阅读 nanoGPT 核心源码

  Day 08--09              Sampling                实现
                                                  Temperature、Top-K、Top-P

  Day 10--11              Prefill 与 Decode       测量 TTFT、TPS、TPOT

  Day 12--14              KV Cache 与推理框架     部署本地模型并测试性能

  Day 15--16              Prompt 与 Context       实现上下文预算管理器

  Day 17--19              RAG                     实现带引用的知识库问答

  Day 20--21              Tool Calling 与 MCP     实现工具注册和调用模块

  Day 22--24              Agent 与 Memory         实现有状态的任务执行 Agent

  Day 25--27              Evals 与 Observability  构建评估集及调用链追踪

  Day 28--30              综合项目                完成 GitHub 项目学习助手
  ---------------------------------------------------------------------------

### 每个阶段的验收标准

-   [ ] 能解释核心概念，而不只是记住术语。
-   [ ] 能独立运行对应开源项目。
-   [ ] 能阅读关键源码并画出核心流程。
-   [ ] 能完成一个可运行的最小 Demo。
-   [ ] 能通过测试或评估验证实现结果。
-   [ ] 能记录问题、结论和下一步改进方向。

------------------------------------------------------------------------

## 十四、综合实战：GitHub 项目知识学习系统

结合 GitHub
项目知识学习系统的目标，可以将上述知识应用到一个综合项目中，而不是学习大量相互独立的
Demo。

### 14.1 项目目标

输入一个 GitHub 仓库地址，系统能够：

1.  分析项目架构。
2.  提取项目知识点。
3.  生成学习路径。
4.  解释源码。
5.  布置实践任务。
6.  评估学习成果。
7.  保存学习记录。

### 14.2 系统架构

``` text
Web UI / Learning Dashboard
  - 学习计划
  - 源码问答
  - 进度管理
          |
API Gateway / FastAPI
  - 认证
  - 限流
  - 请求管理
          |
Learning Agent
  - 项目分析
  - 知识提取
  - 任务编排
          |
Context Engineering
  - 代码检索
  - 学习历史
  - Token Budget
          |
Model Gateway
  - 模型路由
  - Tool Calling
  - Structured Output
          |
Data Infrastructure
  - PostgreSQL
  - pgvector
  - Redis
  - Git
          |
Evals / Tracing / Monitoring
```

### 14.3 项目与知识点的对应关系

  功能模块          实践知识
  ----------------- -----------------------------------
  GitHub 仓库导入   Git、异步任务、文件解析
  源码切分          Tokenizer、AST、Chunking
  代码知识库        Embedding、RAG、Hybrid Search
  项目架构分析      LLM、Context Engineering
  学习路径生成      Structured Output、Agent Planning
  源码问答          Retrieval、Rerank、Grounding
  编程练习          Tool Calling、代码执行沙箱
  学习记录          PostgreSQL、Memory、State
  学习效果评估      Evals、测试用例
  成本管理          Token Budget、Caching
  系统监控          Tracing、Metrics、Logging

### 14.4 建议的 MVP 开发顺序

**第一阶段：仓库导入与分析**

-   输入 GitHub 仓库地址。
-   拉取 README、目录结构和关键源码。
-   识别语言、框架、模块及入口文件。
-   生成项目概览和初步架构图。

**第二阶段：知识库与源码问答**

-   对源码进行合理切分。
-   建立向量索引和关键词索引。
-   实现混合检索与重排序。
-   回答时提供文件路径和代码片段引用。

**第三阶段：学习路径生成**

-   根据项目结构提取知识点。
-   建立知识点依赖关系。
-   按学习目标和时间生成每日计划。
-   为每个知识点生成阅读、练习和验收任务。

**第四阶段：学习记录与评估**

-   记录每日完成情况。
-   保存学习笔记和代码练习结果。
-   通过测验和项目任务评估掌握程度。
-   根据评估结果调整后续学习计划。

**第五阶段：Agent 化**

-   引入工具调用。
-   支持自动分析代码和执行测试。
-   支持任务状态持久化与断点恢复。
-   加入人工审批和执行安全控制。

------------------------------------------------------------------------

## 十五、核心知识总结

  知识点                必须建立的认知
  --------------------- --------------------------------------
  LLM                   本质上通过概率分布生成序列
  Token                 模型处理信息及资源计量的基本单位
  Transformer           主流 LLM 的核心网络架构
  Attention             建立上下文信息之间的关联
  Sampling              控制生成策略和输出多样性
  Context Window        当前推理的有限工作空间
  Context Engineering   管理模型需要的信息
  Prefill               处理输入序列并建立推理状态
  Decode                逐步生成输出序列
  KV Cache              复用历史 K/V，以显存换计算效率
  Hallucination         语言生成不等于事实验证
  RAG                   为模型提供外部知识和证据
  Agent                 将模型能力与工具、状态和执行机制结合
  Evals                 系统化衡量 AI 应用质量
  LLMOps                管理 AI 应用的生产生命周期

最终需要建立三种工程思维：

### 1. 模型思维

理解 LLM 能做什么、不能做什么，以及为什么会失败。

### 2. 系统思维

理解如何将模型、数据、工具、状态和基础设施组合为完整系统。

### 3. 生产思维

不仅关注功能能否实现，还要关注准确率、可靠性、延迟、成本、安全性和可维护性。

这三种思维，是 AI Engineering 区别于简单调用模型 API 的核心所在。

------------------------------------------------------------------------

## 参考资料

### 论文

-   [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
-   [Lost in the Middle: How Language Models Use Long
    Contexts](https://arxiv.org/abs/2307.03172)

### 开源项目

-   [tiktoken](https://github.com/openai/tiktoken)
-   [SentencePiece](https://github.com/google/sentencepiece)
-   [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers)
-   [FlashAttention](https://github.com/Dao-AILab/flash-attention)
-   [nanoGPT](https://github.com/karpathy/nanoGPT)
-   [vLLM](https://github.com/vllm-project/vllm)
-   [SGLang](https://github.com/sgl-project/sglang)
-   [llama.cpp](https://github.com/ggml-org/llama.cpp)
-   [LlamaIndex](https://github.com/run-llama/llama_index)
-   [LangGraph](https://github.com/langchain-ai/langgraph)
-   [OpenAI Agents SDK](https://github.com/openai/openai-agents-python)
-   [Ragas](https://github.com/explodinggradients/ragas)
-   [Langfuse](https://github.com/langfuse/langfuse)
