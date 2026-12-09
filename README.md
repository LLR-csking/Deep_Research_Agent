# 🔬 DeepResearch Agent v2.0

> 基于 **LangGraph + 前置 4 路意图/复杂度路由 + 多租户混合 RAG + 三层持久化记忆（L0/L1/L2）+ 纵深安全隔离 + 官方 MCP SDK v2 + FastAPI SSE** 构建的生产级自动化深度研究智能体。

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-purple.svg)](https://github.com/langchain-ai/langgraph)
[![MCP](https://img.shields.io/badge/Protocol-MCP%20SDK%20v2-green.svg)](https://modelcontextprotocol.io/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20SSE-009688.svg)](https://fastapi.tiangolo.com/)
[![SQLite](https://img.shields.io/badge/Memory-L0%2FL1%2FL2%20SQLite-orange.svg)](https://www.sqlite.org/)

---

## 🎯 项目简介

面向复杂技术调研与私有知识库问答场景，本项目从零设计并实现了一套高可靠、多租户隔离的自动化深度研究系统。针对生产级 Agent 落地中面临的五大核心工程痛点——**纯向量检索漏召回专有名词、长对话上下文腐烂（Context Rot）与 Token 暴涨、简单与复杂请求一刀切导致延迟过高、跨会话记忆丢失与旧偏好冲突、以及外部上传文档带来的间接提示词注入与跨用户数据泄露风险**——系统完整落地了前置意图/复杂度 4 路路由、结构感知文档切分与多租户混合检索、L0/L1/L2 三层持久化记忆引擎、四层纵深安全防御、官方 MCP 跨进程工具服务，并通过 **AB 交换位置交叉盲评（Swap-Position LLM-as-a-Judge）** 构建了可复现的自动化量化评测体系。

---

## 🏗️ 系统架构（v2.0）

```mermaid
flowchart LR
    UI["Streamlit 交互前端 / 客户端"] -- "SSE 流式查询 / 文档上传 / 记忆面板" --> API["FastAPI 异步流式后端<br/>(Lifespan 索引预热 / 安全守卫 / Pydantic 校验)"]
    API <--> MEM["三层持久化记忆引擎 (SQLite)<br/>L0 原始分级日志(防BigKey, 永不删)<br/>L1 AsyncSqliteSaver 断点持久化<br/>L2 软遗忘长期记忆(演进链+艾宾浩斯召回)"]
    API -- "graph.astream()" --> RT{"0. Router<br/>前置 4 路意图识别与复杂度分流"}

    RT -- "闲聊 / 通用直答" --> DR["DirectReply<br/>零检索极速回应"] --> E((END))
    RT -- "模糊 / 许愿式需求" --> CL["Clarify<br/>主动反问 2~3 个澄清问题"] --> E
    RT -- "明确单跳 / 报错码直查" --> FR["FastRAG<br/>多租户混合检索 + Rerank 极速直出"] --> E

    RT -- "复杂多跳 / 综合权衡" --> P["1. Planner<br/>结合 L2 记忆拆解子问题"]
    P --> R["2. Researcher<br/>asyncio.gather 并发取证"]
    R <--> RAG["多租户两阶段混合 RAG<br/>结构感知递归切分 + Pre-Filtering 租户隔离<br/>BM25 + Dense + RRF(k=60) + 防注入 Rerank"]
    R <--> MCP["官方 MCP v2 Server (Stdio)<br/>web_search / save_note / convert_document_to_markdown<br/>Resources / Prompts / 沙箱路径锁死"]
    R --> N["3. NoteKeeper<br/>GSSC 去噪 + XML 沙箱并发压缩笔记"]
    N --> W["4. Writer<br/>U 型注意力编排 + Token 预算 + 输出脱敏"]
    W --> F["5. Reflector<br/>质量审查与软硬双层防死循环熔断"]
    F -- "缺证据 且 revision < max_revisions" --> R
    F -- "通过 / 软熔断<br/>MCP 落盘 + L0/L2 异步整合" --> E
```

---

## ✨ 核心工程特性

### 1. 前置 4 路意图识别与查询复杂度路由（Intent & Complexity Router）
- 在进入重型五节点状态图之前，先由 `router_node` 进行轻量意图识别与复杂度分流：
  - **`chitchat_or_direct`**：日常闲聊与寒暄直接响应（~3s），零检索算力浪费；
  - **`clarify_ambiguous`**：精准识别“许愿式/模糊开放需求”（如“帮我做一个很牛的系统”），主动抛出 2~3 个澄清问题而非盲目空跑；
  - **`simple_rag`**：单跳报错码、公式或单文档直查走 `fast_rag_node`（混合检索 + Rerank + 诚实拒答边界），耗时降至 **9~13s（提速 6~8 倍）**；
  - **`deep_research`**：跨文档多跳与方案权衡课题进入完整五节点深度研究闭环，配合 `revision_count < max_revisions` 软熔断与 `recursion_limit` 硬熔断杜绝死循环。

### 2. 三层持久化记忆引擎（L0 / L1 / L2，物理零丢失 + 逻辑软遗忘）
- **L0 原始分级对话日志（`conversation_logs`）**：按 `user_id → conversation_id → session_id → turn_index` 四级拆分并建立联合索引（遵循最左前缀原则），超长会话自动切分 `session_id` 彻底杜绝 BigKey / 写放大问题；**所有对话（含闲聊）追加落盘、永不物理删除**，保障审计与离线数据资产完整；
- **L1 短期会话断点持久化（`AsyncSqliteSaver`）**：以官方 SQLite Checkpointer 落盘至 `data/memory/checkpoints.db`，进程重启后可按 `thread_id` 无缝恢复状态快照；
- **L2 软遗忘长期记忆（`long_term_memories`）**：
  - 支持 `user / team / agent` 多作用域隔离；
  - 每轮结束后由异步 `MemoryConsolidator` 决策 `ADD / UPDATE / ARCHIVE / NOOP`（纯闲聊自动 `NOOP` 不污染推理上下文；偏好变更时旧记录不删，转为 `status='superseded'` 并写入 `superseded_by` 演进链）；
  - 采用三维加权公式召回：`0.5 × 语义相似度 + 0.3 × exp(-λ·Δt) 艾宾浩斯时间衰减 + 0.2 × 重要度`，命中后自动刷新 `last_accessed_at` 与 `access_count`（抗遗忘再激活），过期临时记忆自动转入 `archived` 冷归档。

### 3. 文档摄入、结构感知递归切分与多租户两阶段混合 RAG
- **解析外置解耦，切分索引内聚**：通过官方 **MCP Tool** `convert_document_to_markdown`（接入 `pypdf`）将用户上传的 `.pdf / .txt / .md` 统一归一化为标准 Markdown，隔离重依赖与解析故障域；
- **结构感知递归切分（`rag/chunker.py`）**：按 Markdown `# ~ ####` 标题树维护章节面包屑 `section_path`（自动保护代码块内 `#` 注释），按 `380 tokens` 上限 + `60 tokens（~15%）` Overlap 递归切分；
- **多租户前置过滤 + 动态增量索引（`HybridRetriever`）**：`add_chunks()` 仅对新增切片计算向量并复用 SHA-256 磁盘缓存；BM25（中英+代号混合分词 `tokenize_mixed`）与 L2 归一化向量检索均在打分前执行 `owner_id in {"public", user_id}` **前置过滤（Pre-Filtering）**，再经 RRF（$k=60$）融合与可插拔 `LLMReranker` 精排；
- **GSSC 上下文工程**：`NoteKeeper` 去噪并并发压缩原文为带 `[Doc-ID]` / `[MCP-ID]` 溯源的结构化 `ResearchNote`，原始长文用完即弃；`Writer` 采用 **U 型注意力布局**对抗 Lost in the Middle，深度研究任务平均节省 **59.8% Token**。

### 4. 四层纵深安全防御与多租户隔离（Security Guard）
1. **上传与路径沙箱**：白名单后缀（`.pdf/.md/.txt`）、5MB 体积上限、禁 `.env`、按用户分目录存储 + `resolve().is_relative_to()` 阻断路径穿越；MCP 转换工具路径严格锁死在 `data/uploads/` 内；
2. **间接提示词注入防线 + XML 数据沙箱**：切片入库与压缩前扫描 6 类中英提示词注入与边界逃逸特征并就地中和；检索片段与记忆块在 `LLMReranker / NoteKeeper / Writer` 中统一使用 `<untrusted_document>` / `<untrusted_memory>` 包裹并转义闭合标签，严格实现指令与数据隔离；
3. **全链路多租户防越权（IDOR 防护）**：除 RAG 前置过滤与 L0/L2 租户隔离外，L1 Checkpointer 强制为 `thread_id` 绑定租户命名空间前缀（`user_id:thread_id`），杜绝跨用户恢复他人会话状态；
4. **输出侧凭证脱敏**：返回前端与 MCP 落盘前自动屏蔽意外出现的 `sk-...`、`ghp_...`、`Bearer` Token 与私钥块。

### 5. FastAPI SSE 流式微服务与延迟调优
- 基于 `lifespan` 启动预热检索索引与三层记忆库；提供 `/api/research/stream`（SSE 逐节点实时推送 + `X-Accel-Buffering: no` + 捕获 `asyncio.CancelledError` 断连止损）、`/api/memory/{user_id}` 记忆全景与软归档接口、`/api/docs/upload` 私有文档上传接口；
- 结合 `reasoning_effort="low"` 快慢思考分级路由、`asyncio.gather` 并发取证/压缩及前置 4 路分流，端到端耗时从初版 `1076s` 优化至深度研究 `~60s`、单跳直查 `9~13s`（10 题均值 `37.4s`）。

---

## 📊 自动化量化评测结果（v2.0 · 10 题 4 维基准）

采用 **控制变量 A/B 实验 + AB 交换位置交叉盲评（Swap-Position LLM-as-a-Judge，消除位置偏见）+ 客观正则引用/Token 统计**，在覆盖「精确代号排查、跨文档多跳推理、架构权衡对比、边界无资料抗幻觉拒答」4 类共 **10 道测试题**上对比纯向量单轮 RAG（Baseline）与本项目（Ours v2.0）：

| 评测指标 | Baseline（纯向量 Top-5 单轮直塞） | **Ours（DeepResearch v2.0 智能路由）** | 提升 / 变化 |
| :--- | :---: | :---: | :---: |
| **综合加权评分（0~10）** | 8.51 | **9.00** | **+5.8%** |
| **引用忠实度 & 抗幻觉（0~10）** | 7.97 | **9.30** | **+16.7%** |
| **问题覆盖度（0~10）** | 8.93 | **8.97** | **+0.4%** |
| **结构清晰度（0~10）** | 8.78 | **8.43** | **-4.0%**（较 v1.0 明显改善） |
| **平均规范引用数（客观正则）** | 0.9 条 | **9.8 条** | **+988.9%** |
| **平均单题耗时（Router 智能分流）** | 6.6s | **37.4s**（FastRAG 5 题 / Deep 5 题） | 简单题 `9.1~12.8s`（较五节点提速 6~8 倍） |
| **GSSC 上下文压缩率（深度研究均值）** | 无压缩（基线均值 1254 tok） | **3662 → 1395 tok** | **平均节省 59.8% Token** |
| **MCP 跨进程工具调用成功率** | N/A | **28 / 28（100.0%）** | 稳定跨进程解耦 |
| **AB 交叉盲评胜率（Ours 胜/平/负）** | — | **4 胜 / 5 平 / 1 负** | **90% 不败率** |

> 完整逐题打分与裁判评语见 `outputs/eval/eval_report.md`（本地运行评测脚本自动生成）。

---

## 📁 项目目录结构

```text
deep-research-agent/
├── pyproject.toml                           # uv 依赖与构建配置（v0.2.0）
├── .env.example                             # 环境变量配置模板
├── examples/                                # 独立核心能力演练与端到端自检脚本
│   ├── 01_tool_calling_and_stategraph.py    # Function Calling 容错 + LangGraph 基础
│   ├── 02_hybrid_rag_and_gssc.py            # 混合 RAG + GSSC 笔记压缩演示
│   ├── 03_mcp_langgraph_bridge.py           # 官方 MCP v2 Client/Server 跨进程桥接
│   ├── 04_three_tier_memory.py              # L0/L1/L2 三层记忆引擎自检（含重启恢复/衰减/演进链）
│   ├── 05_rag_chunking_and_security.py      # MCP 转 MD + 结构切分 + 防注入 + 多租户隔离自检
│   └── 06_intent_complexity_router.py       # 前置 4 路意图识别与复杂度路由实测
└── src/deep_research/
    ├── config.py                            # 全局配置、Embedding 客户端与快慢思考路由封装
    ├── cli.py                               # 命令行端到端流式运行入口
    ├── security/
    │   └── guard.py                         # 上传校验 + 提示词防注入 + XML 沙箱 + IDOR 防护 + 脱敏
    ├── memory/
    │   ├── schemas.py                       # L0/L2 记忆与整合决策 Pydantic 契约
    │   ├── checkpointer.py                  # L1 官方 AsyncSqliteSaver 断点持久化封装
    │   ├── store.py                         # L0 分级日志 + L2 软遗忘与艾宾浩斯混合召回引擎
    │   └── extractor.py                     # L2 轻量 LLM 异步记忆提炼与冲突演进器
    ├── tools/
    │   └── registry.py                      # 原生 Function Calling Schema 导出与三层容错执行
    ├── rag/
    │   ├── corpus.py                        # 共享公共工程知识库（owner_id="public"）
    │   ├── chunker.py                       # 结构感知 Markdown 递归切分器（含注入扫描）
    │   └── hybrid_retriever.py              # 多租户前置过滤 + 增量索引 + BM25/Dense/RRF/Rerank
    ├── context/
    │   └── compressor.py                    # GSSC 上下文工程（XML 沙箱筛选/压缩/U 型编排）
    ├── mcp_server/
    │   └── research_server.py               # 官方 MCP SDK v2 服务端（检索/落盘/文档转 MD）
    ├── mcp_client/
    │   └── bridge.py                        # Stdio MCP Client + LangGraph 动态工具桥接
    ├── graph/
    │   ├── state.py                         # ResearchState 全局共享状态与 Reducer 定义
    │   └── deep_research_graph.py           # 4 路路由 + 五节点深度研究状态图核心引擎
    ├── api/
    │   └── server.py                        # FastAPI SSE 流式服务 + 记忆管理 + 私有文档上传接口
    ├── ui/
    │   └── streamlit_app.py                 # Streamlit 实时进度、记忆画像与私有文档上传前端
    └── eval/
        ├── dataset.py                       # 10 题 4 维自动化评测集
        ├── judge.py                         # 防位置偏见 AB 交换位置交叉盲评裁判
        └── benchmark.py                     # Baseline vs Ours 对比跑分与报告导出脚本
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

### 2. 启动前后端分离服务（FastAPI SSE + Streamlit 界面）
```powershell
# 终端 1：启动 FastAPI SSE 后端（自动生成 Swagger 文档：http://127.0.0.1:8000/docs）
uv run uvicorn deep_research.api.server:app --reload --host 127.0.0.1 --port 8000

# 终端 2：启动 Streamlit 实时演示页（支持 4 路路由、L0/L2 记忆画像与私有文档上传：http://localhost:8501）
uv run streamlit run src/deep_research/ui/streamlit_app.py
```

### 3. 一键复现核心模块自检与 10 题自动化评测
```powershell
# 验证三层持久化记忆引擎（加 --live-llm 额外验证真实 LLM 异步提炼）
uv run python examples/04_three_tier_memory.py --live-llm

# 验证 MCP 转 MD + 结构感知递归切分 + 防注入 + 多租户 RAG 前置过滤隔离
uv run python examples/05_rag_chunking_and_security.py

# 验证前置 4 路意图识别与查询复杂度路由
uv run python examples/06_intent_complexity_router.py

# 一键复现完整 10 题 Baseline vs Ours v2.0 量化对比评测
uv run python -m deep_research.eval.benchmark --limit 10
```
