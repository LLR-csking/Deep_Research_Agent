# 🔬 DeepResearch Agent

> 基于 **LangGraph + 混合 RAG + GSSC 上下文工程 + 官方 MCP SDK v2 + FastAPI SSE** 构建的生产级自动化深度研究智能体。

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-purple.svg)](https://github.com/langchain-ai/langgraph)
[![MCP](https://img.shields.io/badge/Protocol-MCP%20SDK%20v2-green.svg)](https://modelcontextprotocol.io/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20SSE-009688.svg)](https://fastapi.tiangolo.com/)

---

## 🎯 项目简介

针对长程自动化调研场景中普遍存在的 **纯向量检索专有名词漏召回、多轮检索原文堆叠导致上下文腐烂（Context Rot）与 Token 暴涨、反思死循环、长耗时任务前端白屏** 等工程痛点，本项目从零设计并实现了一套完整的五节点深度研究系统，并配套 **AB 交换位置交叉盲评（Swap-Position LLM-as-a-Judge）** 自动化评测基准。

*(推荐将你在 Day 5 Streamlit 演示页录制的 30 秒实时流式进度 GIF 放到 `docs/demo.gif` 后取消下行注释)*
<!-- ![DeepResearch Demo](docs/demo.gif) -->

---

## 🏗️ 系统架构

```mermaid
flowchart LR
    UI["Streamlit 演示页 / 客户端"] -- "POST /api/research/stream (SSE)" --> API["FastAPI 异步流式后端<br/>(Lifespan 索引预热 / Pydantic 校验)"]
    API -- "graph.astream()" --> P["1. Planner<br/>Pydantic 结构化拆解子问题"]
    P --> R["2. Researcher<br/>asyncio.gather 并发取证"]
    R <--> RAG["两阶段混合 RAG<br/>BM25(jieba+代号) + Dense + RRF(k=60) + Rerank<br/>+ 本地 SHA-256 向量缓存"]
    R <--> MCP["官方 MCP v2 Server (Stdio)<br/>Tools / Resources / Prompts<br/>(web_search / save_note)"]
    R --> N["3. NoteKeeper<br/>GSSC 去噪 + 并发压缩笔记<br/>原文即弃，仅留 [Doc-ID] 结构化笔记"]
    N --> W["4. Writer<br/>U 型注意力编排 + Token 硬预算写作"]
    W --> F["5. Reflector<br/>覆盖度与引用质量审查"]
    F -- "缺证据 且 revision < max_revisions" --> R
    F -- "通过 / 触发软熔断<br/>调 MCP 持久化落盘" --> E((END))
```

---

## ✨ 核心工程亮点

1. **有向状态图编排与双层防死循环熔断（LangGraph）**
   - 精细区分状态更新策略：`pending_queries` 采用覆盖语义（被打回补查时仅检索缺口，绝不重查旧问题），`structured_notes` 采用 `Annotated[..., operator.add]` 追加语义，原始冗长文本 `raw_findings` 经压缩后立刻清空；
   - 双层熔断保护：**业务级软熔断**（`revision_count >= max_revisions` 时优雅落盘当前最佳报告）+ **框架级硬熔断**（`recursion_limit`），并接入 `Checkpointer` 支持会话隔离与状态快照。
2. **两阶段混合检索与持久化向量缓存（Hybrid RAG）**
   - 针对中文无空格与技术报错码易被切碎的痛点，实现 `tokenize_mixed`（正则保留 `ERR-4092`、`GSSC-2025` 等完整代号 + `jieba` 搜索引擎分词）；
   - 双路召回（BM25 + L2 归一化向量点积余弦检索）→ **RRF 倒数排名融合（$k=60$）**消除量纲差异 → 可插拔 `BaseReranker` / `LLMReranker` 精排；
   - 引入本地 SHA-256 磁盘向量缓存（`data/index/embedding_cache.json`）与 FastAPI `lifespan` 内存预热，避免重复调 Embedding API。
3. **GSSC 上下文工程与抗 Lost in the Middle 编排**
   - `Select` 按 Rerank 分数阈值去重过滤低相关噪声 → `Compress` 将多篇长原文压缩为带 `[Doc-ID]` / `[MCP-ID]` 溯源的 `ResearchNote` → `Structure` 采用 **U 型注意力布局**（核心目标与首条笔记置顶、最新反思与硬约束置底）并实施硬 Token 预算裁剪。
4. **官方 MCP SDK v2 跨进程解耦**
   - 手写基于官方 `MCPServer` 的服务端，完整覆盖 **Tools / Resources / Prompts** 三大原语（含路径穿越安全校验与 `stderr` 日志隔离防污染 JSON-RPC）；
   - 自研轻量 `MCPToolBridge` 动态发现远端 Schema 并通过 `pydantic.create_model` 转为 LangGraph 工具，服务端热扩展工具时 Agent 端零代码改动。
5. **FastAPI SSE 流式微服务与 10 倍性能调优**
   - 通过逐节点耗时剖析定位到推理模型默认深度思考与串行压缩瓶颈，落地 **`reasoning_effort="low"` 快慢思考分级路由 + `asyncio.gather` 并发压缩**，端到端耗时从 **`1076s` 降至 `~100s`（降幅 ~90%）**；
   - 提供标准 SSE 流式接口（含 `X-Accel-Buffering: no` 抗 Nginx 缓冲与 `asyncio.CancelledError` 断连止损防烧 Token）。

---

## 📊 自动化量化评测结果（10 题 4 维基准）

采用 **控制变量 A/B 实验 + AB 交换位置交叉盲评（Swap-Position LLM-as-a-Judge，消除位置偏见）+ 客观正则引用/Token 统计**，在覆盖「精确代号排查、跨文档多跳推理、架构权衡对比、边界无资料抗幻觉拒答」4 类共 **10 道评测题**上对比普通单轮纯向量 RAG（Baseline）与本项目（Ours）：

| 评测指标 | Baseline（纯向量 Top-5 单轮直塞） | Ours（五节点 DeepResearch） | 提升 / 变化 |
| :--- | :---: | :---: | :---: |
| **综合加权评分（0~10）** | 8.65 | **8.79** | **+1.6%** |
| **引用忠实度 & 抗幻觉（0~10）** | 8.43 | **8.75** | **+3.8%** |
| **问题覆盖度（0~10）** | 8.78 | **9.10** | **+3.6%** |
| **平均规范引用数（客观正则）** | 1.6 条 | **14.5 条** | **+806.2%（提升 9 倍）** |
| **GSSC 上下文压缩率（10 题均值）** | 无压缩（基线均值 1254 tok） | **3501 → 1309 tok** | **平均节省 60.4% Token** |
| **MCP 跨进程工具调用成功率** | N/A | **56 / 56（100.0%）** | 稳定跨进程解耦 |
| **端到端延迟调优（剖析前后）** | — | **1076s → ~100s** | **耗时下降 ~90%** |

### 🔍 误差分析与下一步迭代规划（v0.2 Roadmap）
- **实测发现**：在需要跨文档综合权衡与严谨溯源的复杂问题（Q05 `9.30`、Q07 `9.55`、Q08 `8.55`）上，Ours 显著优于 Baseline；而在简单单文档直查题（Q01、Q09）上，五节点报告略显冗长（结构清晰度 `-6.4%`）。同时交叉盲评校验出裁判换位一致性为 `7/10`，证明单次盲评确实存在位置偏见。
- **v0.2 演进方向**：
  1. 引入前置 **Query Complexity Router**：简单单跳直查走轻量单轮 RAG，复杂多跳课题才路由到五节点 DeepResearch；
  2. 将 `MemorySaver` 替换为 `PostgresSaver` / `SqliteSaver` 实现生产级跨重启持久化，并接入 `Human-in-the-Loop` 规划确认节点；
  3. 支持异构更强模型充当评测裁判，并接入 LangSmith / Phoenix 全链路 Tracing。

---

## 📁 项目目录结构

```text
deep-research-agent/
├── pyproject.toml                       # uv 依赖与构建配置
├── .env.example                         # 环境变量模板（智谱 / 千问 / Tavily 可选）
└── src/deep_research/
    ├── config.py                        # 统一配置、Embedding 客户端与快慢思考路由封装
    ├── rag/
    │   ├── corpus.py                    # 14 篇共享本地工程知识库
    │   └── hybrid_retriever.py          # 混合分词 + BM25 + L2 向量(带缓存) + RRF + Rerank
    ├── context/
    │   └── compressor.py                # GSSC 上下文工程（筛选/笔记压缩/U 型预算编排）
    ├── mcp_server/
    │   └── research_server.py           # 官方 MCP SDK v2 服务端（Tools/Resources/Prompts）
    ├── mcp_client/
    │   └── bridge.py                    # 零黑盒 Stdio MCP Client + LangGraph 动态桥接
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
# 复制环境变量模板，填入你的智谱 API Key（可选配置千问 Embedding / Tavily 联网搜索）
copy .env.example .env

# 使用 uv 一键创建虚拟环境并同步依赖
uv sync
```

### 2. 命令行运行完整五节点 DeepResearch
```powershell
uv run python -m deep_research.day4_demo
# 或传入自定义课题：
uv run python -m deep_research.day4_demo "对比 MCP、A2A 与 Agent Skills 的差异"
```

### 3. 启动前后端分离服务（FastAPI SSE + Streamlit 演示页）
```powershell
# 终端 1：启动 FastAPI SSE 后端（自动生成 Swagger 文档：http://127.0.0.1:8000/docs）
uv run uvicorn deep_research.api.server:app --reload --host 127.0.0.1 --port 8000

# 终端 2：启动 Streamlit 实时演示页（http://localhost:8501）
uv run streamlit run src/deep_research/ui/streamlit_app.py
```

### 4. 一键复现 10 题自动化量化对比评测
```powershell
# 默认跑 4 题速测版，加 --limit 10 复现完整 10 题基准（结果导出至 outputs/eval/eval_report.md）
uv run python -m deep_research.eval.benchmark --limit 10
```

---

## ✅ 7 天工程演进记录
- [x] **Day 1**：原生 Function Calling 异常自愈（`ToolRegistry`）+ LangGraph 最小状态图与 `Checkpointer`
- [x] **Day 2**：混合检索（BM25 + 向量 + RRF + Rerank + 本地缓存）+ GSSC 上下文压缩与笔记
- [x] **Day 3**：官方 MCP SDK v2 服务端（三大原语）+ 零黑盒 MCP Client 动态接入 LangGraph
- [x] **Day 4**：DeepResearch 五节点闭环（Planner → Researcher → NoteKeeper → Writer → Reflector）+ 10 倍延迟调优
- [x] **Day 5**：FastAPI SSE 流式微服务 + Streamlit 实时演示页
- [x] **Day 6**：10 题 4 维自动化评测（Swap-Position LLM-as-a-Judge）与 Baseline 量化对比
- [x] **Day 7**：完整架构文档、真实评测数据与求职交付打包上线
