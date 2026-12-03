# 🔬 DeepResearch Agent

> 基于 **LangGraph + 混合 RAG + GSSC 上下文工程 + 官方 MCP SDK v2 + FastAPI SSE** 构建的生产级自动化深度研究智能体。

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-purple.svg)](https://github.com/langchain-ai/langgraph)
[![MCP](https://img.shields.io/badge/Protocol-MCP%20SDK%20v2-green.svg)](https://modelcontextprotocol.io/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20SSE-009688.svg)](https://fastapi.tiangolo.com/)

---

## 🎯 项目简介

面向复杂技术调研与多源知识整合场景，本项目从零设计并实现了一套端到端的自动化深度研究系统。针对长程 Agent 普遍存在的 **纯向量检索专有名词漏召回、多轮检索原文堆叠引发上下文腐烂（Context Rot）与 Token 暴涨、反思死循环及长耗时请求前端白屏** 等工程痛点，系统整合了多节点有向状态图编排、两阶段混合检索、结构化笔记压缩、官方 MCP 工具服务解耦、FastAPI SSE 异步流式推送以及 **AB 交换位置交叉盲评（Swap-Position LLM-as-a-Judge）** 自动化评测基准。

---

## 🏗️ 系统架构

```mermaid
flowchart LR
    UI["Streamlit 交互前端 / 客户端"] -- "POST /api/research/stream (SSE)" --> API["FastAPI 异步流式后端<br/>(Lifespan 索引预热 / Pydantic 校验)"]
    API -- "graph.astream()" --> P["1. Planner<br/>Pydantic 结构化拆解子问题"]
    P --> R["2. Researcher<br/>asyncio.gather 并发取证"]
    R <--> RAG["两阶段混合 RAG<br/>BM25(中文+代号分词) + Dense + RRF(k=60) + Rerank<br/>+ 本地 SHA-256 向量缓存"]
    R <--> MCP["官方 MCP v2 Server (Stdio)<br/>Tools / Resources / Prompts<br/>(web_search / save_note)"]
    R --> N["3. NoteKeeper<br/>GSSC 去噪 + 并发压缩笔记<br/>原文即弃，仅留 [Doc-ID] 结构化笔记"]
    N --> W["4. Writer<br/>U 型注意力编排 + Token 硬预算写作"]
    W --> F["5. Reflector<br/>覆盖度与引用质量审查"]
    F -- "缺证据 且 revision < max_revisions" --> R
    F -- "通过 / 触发软熔断<br/>调 MCP 持久化落盘" --> E((END))
```

---

## ✨ 核心工程特性

1. **有向状态图编排与双层防死循环熔断（LangGraph）**
   - 基于 `Annotated` Reducer 精细区分状态语义：待查子问题队列（`pending_queries`）采用覆盖更新（被打回补查时仅查缺口、避免重复检索），结构化笔记（`structured_notes`）采用跨轮追加，原始长文本（`raw_findings`）压缩后即清空；
   - 实现 **业务级软熔断**（达到 `max_revisions` 时优雅落盘当前最佳报告）+ **框架级硬熔断**（`recursion_limit`），配合 `Checkpointer` 支持会话隔离与状态快照。
2. **两阶段混合检索与持久化向量缓存（Hybrid RAG）**
   - 设计中英混合分词器 `tokenize_mixed`（正则保留 `ERR-4092`、`GSSC-2025` 等技术代号 + `jieba` 搜索引擎分词）；
   - 双路召回（BM25 + L2 归一化向量点积检索）→ **RRF 倒数排名融合（$k=60$）**消除量纲差异 → 可插拔 `BaseReranker` / `LLMReranker` 精排；
   - 引入本地 SHA-256 磁盘向量缓存（`data/index/embedding_cache.json`）与 FastAPI `lifespan` 启动预热，避免重复调用 Embedding 接口。
3. **GSSC 上下文工程与抗 Lost in the Middle 编排**
   - `Select` 按精排阈值去重过滤低分噪声 → `Compress` 将多篇冗长原文提炼为带 `[Doc-ID]` / `[MCP-ID]` 溯源的结构化 `ResearchNote` → `Structure` 采用 **U 型注意力布局**（核心目标与首条笔记置顶、最新反思与约束置底）并严格执行 Token 硬预算裁剪。
4. **官方 MCP SDK v2 跨进程解耦**
   - 基于官方 `MCPServer` 手写 Stdio 服务端，完整实现 **Tools / Resources / Prompts** 三大原语（含路径穿越防护与 `stderr` 日志隔离防污染 JSON-RPC 流）；
   - 自研轻量 `MCPToolBridge` 动态发现远端 Schema 并通过 `pydantic.create_model` 挂载至 LangGraph，实现服务端工具零侵入热扩展。
5. **FastAPI SSE 流式微服务与 10 倍延迟优化**
   - 基于 `StreamingResponse` 封装 LangGraph `astream` 实时逐节点推送进度，显式配置 `X-Accel-Buffering: no` 抗反代缓冲，并捕获 `asyncio.CancelledError` 在客户端断连时立即中止下游协程防空跑烧 Token；
   - 通过逐节点耗时剖析定位推理模型默认深度思考与串行压缩瓶颈，落地 **`reasoning_effort="low"` 快慢思考分级路由 + `asyncio.gather` 并发压缩**，端到端耗时从 **`1076s` 降至 `~100s`（降幅 ~90%）**。

---

## 📊 自动化量化评测结果（10 题 4 维基准）

采用 **控制变量 A/B 实验 + AB 交换位置交叉盲评（Swap-Position LLM-as-a-Judge，消除位置偏见）+ 客观正则引用/Token 统计**，在覆盖「精确代号排查、跨文档多跳推理、架构权衡对比、边界无资料抗幻觉拒答」4 类共 **10 道测试题**上对比纯向量单轮 RAG（Baseline）与本项目（Ours）：

| 评测指标 | Baseline（纯向量 Top-5 单轮直塞） | Ours（五节点 DeepResearch） | 提升 / 变化 |
| :--- | :---: | :---: | :---: |
| **综合加权评分（0~10）** | 8.65 | **8.79** | **+1.6%** |
| **引用忠实度 & 抗幻觉（0~10）** | 8.43 | **8.75** | **+3.8%** |
| **问题覆盖度（0~10）** | 8.78 | **9.10** | **+3.6%** |
| **平均规范引用数（客观正则）** | 1.6 条 | **14.5 条** | **+806.2%（提升 9 倍）** |
| **GSSC 上下文压缩率（10 题均值）** | 无压缩（基线均值 1254 tok） | **3501 → 1309 tok** | **平均节省 60.4% Token** |
| **MCP 跨进程工具调用成功率** | N/A | **56 / 56（100.0%）** | 稳定跨进程解耦 |
| **端到端延迟优化（剖析前后）** | — | **1076s → ~100s** | **耗时下降 ~90%** |

### 🔍 误差分析与 Roadmap
- **实测洞察**：在需要跨文档综合权衡与严格引用溯源的复杂问题（Q05 `9.30`、Q07 `9.55`、Q08 `8.55`）上，Ours 显著优于 Baseline；而在简单单文档直查题（Q01、Q09）上，五节点报告偏冗长（结构清晰度 `-6.4%`）。同时交叉盲评校验出裁判换位一致性为 `7/10`，印证了消除位置偏见的必要性。
- **v0.2 演进规划**：
  - [ ] 引入前置 **Query Complexity Router**：简单单跳直查路由至轻量 RAG，复杂多跳课题路由至五节点 DeepResearch；
  - [ ] 将 `MemorySaver` 替换为 `PostgresSaver` / `SqliteSaver` 实现生产级持久化，并接入 `Human-in-the-Loop` 规划审批节点；
  - [ ] 支持异构更强模型作为评测裁判，并接入全链路 Tracing 可观测性。

---

## 📁 项目目录结构

```text
deep-research-agent/
├── pyproject.toml                       # uv 依赖与构建配置
├── .env.example                         # 环境变量配置模板
├── examples/                            # 独立核心能力演练脚本
│   ├── 01_tool_calling_and_stategraph.py
│   ├── 02_hybrid_rag_and_gssc.py
│   └── 03_mcp_langgraph_bridge.py
└── src/deep_research/
    ├── config.py                        # 全局配置、Embedding 客户端与快慢思考路由封装
    ├── cli.py                           # 命令行端到端流式运行入口
    ├── tools/
    │   └── registry.py                  # 原生 Function Calling Schema 导出与三层容错执行
    ├── rag/
    │   ├── corpus.py                    # 共享本地工程知识库
    │   └── hybrid_retriever.py          # 混合分词 + BM25 + L2 向量(带缓存) + RRF + Rerank
    ├── context/
    │   └── compressor.py                # GSSC 上下文工程（筛选/笔记压缩/U 型预算编排）
    ├── mcp_server/
    │   └── research_server.py           # 官方 MCP SDK v2 服务端（Tools/Resources/Prompts）
    ├── mcp_client/
    │   └── bridge.py                    # Stdio MCP Client + LangGraph 动态工具桥接
    ├── graph/
    │   ├── state.py                     # ResearchState 全局共享状态与 Reducer 定义
    │   └── deep_research_graph.py       # 五节点状态图引擎与 stream_deep_research 流式入口
    ├── api/
    │   └── server.py                    # FastAPI + Lifespan 预热 + SSE 流式微服务
    ├── ui/
    │   └── streamlit_app.py             # Streamlit 实时进度面板与量化仪表盘前端
    └── eval/
        ├── dataset.py                   # 10 题 4 维自动化评测集
        ├── judge.py                     # 防位置偏见 AB 交换位置交叉盲评裁判
        └── benchmark.py                 # Baseline vs Ours 对比跑分与报告导出脚本
```

---

## 🚀 快速开始

### 1. 环境准备
```powershell
# 复制环境变量模板，填入你的 LLM / Embedding API Key（可选配置 TAVILY_API_KEY 开启联网搜索）
copy .env.example .env

# 使用 uv 一键创建虚拟环境并同步依赖
uv sync
```

### 2. 命令行运行完整五节点深度研究
```powershell
uv run python -m deep_research.cli
# 或传入自定义研究课题：
uv run python -m deep_research.cli "对比 MCP、A2A 与 Agent Skills 的差异"
```

### 3. 启动前后端分离服务（FastAPI SSE + Streamlit 界面）
```powershell
# 终端 1：启动 FastAPI SSE 后端（自动生成 Swagger 文档：http://127.0.0.1:8000/docs）
uv run uvicorn deep_research.api.server:app --reload --host 127.0.0.1 --port 8000

# 终端 2：启动 Streamlit 实时演示页（http://localhost:8501）
uv run streamlit run src/deep_research/ui/streamlit_app.py
```

### 4. 一键复现自动化量化评测
```powershell
# 默认运行 4 题速测版，传入 --limit 10 复现完整 10 题基准（报告导出至 outputs/eval/eval_report.md）
uv run python -m deep_research.eval.benchmark --limit 10
```

### 5. 运行独立模块示例
```powershell
uv run python examples/01_tool_calling_and_stategraph.py
uv run python examples/02_hybrid_rag_and_gssc.py
uv run python examples/03_mcp_langgraph_bridge.py
```
