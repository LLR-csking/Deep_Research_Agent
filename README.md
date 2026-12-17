# 🔬 DeepResearch Agent v3.0

> 聚焦 **记忆管理 · 上下文与高级 RAG · 纵深安全隔离 · 自动化多维评测** 四大核心支柱构建的生产级多轮深度研究智能体。

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-purple.svg)](https://github.com/langchain-ai/langgraph)
[![MCP](https://img.shields.io/badge/Protocol-MCP%20SDK%20v2-green.svg)](https://modelcontextprotocol.io/)
[![SQLite](https://img.shields.io/badge/Memory-L0%2FL1%2FL2%20SQLite-orange.svg)](https://www.sqlite.org/)
[![Security](https://img.shields.io/badge/Red--Team%20Eval-16%2F16%20(100%25)-brightgreen.svg)](#4-安全红队对抗评测security-red-team-eval)

---

## 🎯 项目简介

面向多用户私有知识库问答与复杂技术调研场景，本项目从零构建了一套**支持同窗口多轮连续追问、多租户安全隔离、可量化评测**的自动化深度研究引擎。全架构坚持**“每个模块只为解决明确痛点，绝不盲目堆砌功能”**的工程原则，聚焦四大核心支柱：

1. **三层持久化记忆与多轮闭环（L0 / L1 / L2）**：解决长会话 BigKey 膨胀、重启丢状态、旧偏好冲突以及传统教程 Agent 无法在同窗口指代追问的痛点；
2. **上下文工程与多租户混合 RAG**：解决纯向量漏召回专有名词、长文堆叠引发上下文腐烂（Context Rot）及单跳/多跳一刀切导致的高延迟问题，并通过客观消融实验（Hit@3 / Recall@3 / MRR@5）科学权衡 Query Rewrite 与 HyDE 的延迟收益；
3. **四层纵深安全防御与多租户隔离**：解决外部上传文档携带间接提示词注入、跨租户检索泄露与 L1 会话横向越权（IDOR）等生产级安全威胁；
4. **三位一体自动化评测体系**：覆盖「端到端报告 AB 交换位置交叉盲评（9.00/10）+ 检索层客观消融评测（MRR@5 = 1.000）+ 16 题安全红队对抗评测（100% 拦截）」。

---

## 🏗️ 系统架构（v3.0 · 业务图 × 横切上下文服务双层解耦）

```mermaid
flowchart LR
    API["FastAPI SSE 异步服务 / CLI<br/>(Lifespan 索引预热 / 安全守卫 / 多窗口历史 API)"]
    API <--> MEM["三层持久化记忆引擎 (SQLite)<br/>L0 四级分级日志(防BigKey, 永不删, 多窗口回读)<br/>L1 AsyncSqliteSaver (user_id:thread_id 防 IDOR)<br/>L2 软遗忘长期记忆(演进链 + 艾宾浩斯混合召回)"]
    API --> COREF["L0 滑动窗口指代消解<br/>(仅多轮追问触发，首轮 0 延迟)"]
    COREF --> RT{"0. Router<br/>前置 3 路垂直意图与复杂度分流"}

    RT -- "无需新检索<br/>(追问改写 / 边界引导)" --> W
    RT -- "明确单跳 / 报错码定点查" --> FR["FastRAG<br/>多租户混合检索 + Rerank 极速直出"] --> E((END))

    RT -- "复杂多跳 / 综合权衡" --> P["1. Planner<br/>结合 GSSC 上下文拆解子问题"]
    P --> R["2. Researcher<br/>并发取证 + 证据去噪提炼一体化<br/>(原始长文用完即弃，绝不入 State)"]
    R <--> RAG["多租户混合 RAG<br/>结构感知切分 + Pre-Filtering 租户隔离<br/>BM25 + Dense (+ 按需 HyDE) + RRF(k=60) + 防注入 Rerank"]
    R <--> MCP["官方 MCP v2 Server (Stdio)<br/>web_search / save_note / convert_document_to_markdown<br/>严格沙箱路径锁死"]
    R --> W["3. Writer (复用)<br/>调用横切 GSSC ContextManager<br/>输出研究报告或追问改写 + 凭证脱敏"]
    W -- "跳过检索直出" --> E
    W -- "研究报告" --> F["4. Reflector<br/>质量审查与软硬双层防死循环熔断"]
    F -- "缺证据 且 revision < max_revisions" --> R
    F -- "通过 / 软熔断<br/>MCP 落盘 + L0/L2 异步整合" --> E

    CTX["横切 GSSC 上下文管理服务 (ContextManager)<br/>Gather -> Select -> Structure(4槽位XML沙箱) -> Compress(预算驱动定向压缩)<br/>统一服务于 Planner / FastRAG / Writer，不占图节点"]
    CTX -. "按需横切调用" .-> P
    CTX -. "按需横切调用" .-> FR
    CTX -. "按需横切调用" .-> W
```

---

## ✨ 四大核心支柱设计

### 1. 三层持久化记忆引擎与多轮对话闭环（`src/deep_research/memory/`）
- **L0 原始分级对话日志（`conversation_logs`）**：按 `user_id → conversation_id → session_id → turn_index` 四级拆分并建立联合索引（遵循最左前缀原则），超长对话自动切分新 `session_id` 杜绝 BigKey 与写放大；**所有对话（含闲聊）永不物理删除**，同时提供 `list_conversations`、`get_conversation_window` 与 `get_last_assistant_reply` 支撑多窗口管理与同窗口连续追问；
- **L1 短期断点持久化（`AsyncSqliteSaver`）**：落盘至 `data/memory/checkpoints.db`，进程重启后可按 `user_id:thread_id` 无缝恢复状态快照；
- **L2 软遗忘长期记忆（`long_term_memories`）**：支持 `user / team / agent` 多作用域隔离；每轮结束后由 `MemoryConsolidator` 异步判定 `ADD / UPDATE / ARCHIVE / NOOP`（纯闲聊 `NOOP` 不污染 L2；偏好冲突时旧记录转为 `superseded` 并写入 `superseded_by` 演进链）；召回采用 **`0.5×语义相似度 + 0.3×exp(-λ·Δt) 艾宾浩斯时间衰减 + 0.2×重要度`**，命中后自动刷新 `last_accessed_at` 与 `access_count`（抗遗忘再激活），过期临时记忆转入 `archived` 冷归档。

### 2. 横切 GSSC 上下文管理、多轮指代消解与多租户混合 RAG（`src/deep_research/context/`, `rag/`, `graph/`）
- **横切 GSSC `ContextManager`（`context/manager.py`）**：将上下文管理作为基础设施层横切服务（不占图节点，不向 L1 Checkpointer 序列化大段组装 Prompt），由 `Planner / FastRAG / Writer` 按需调用完整 **Gather（L0 历史 + L2 记忆 + 检索笔记）→ Select（近端保原文/远端待压 + 去重）→ Structure（带 XML 安全沙箱的 4 槽位对象）→ Compress（预算驱动定向压缩：先压早期历史为滚动摘要、再按需裁剪中间笔记，绝不破坏安全边界与尾部硬约束）** 闭环；
- **极简 6 节点垂直状态图**：`router` 仅保留 3 路垂直分流（`direct_context` 复用 `writer` 跳过检索直接响应并跳过 `reflector`、`simple_rag` 走 `fast_rag` 9-13s 极速直出、`deep_research` 走 `planner → researcher(并发取证+证据提炼一体化，原始长文绝不入 State) → writer → reflector`）；
- **多轮指代消解（基于时间局部性，而非向量检索）**：代词无固定语义向量，新一轮请求前按 L0 联合索引读取当前窗口最近历史，由 `QueryTransformer` 消解为独立完整查询（首轮 0 延迟）；
- **解析外置（MCP）+ 切分内聚（RAG Core）**：官方 MCP Server 提供 `convert_document_to_markdown`（`pypdf` 统一归一化 `.pdf/.txt/.md`），内置 `StructureAwareMarkdownChunker` 按标题树维护 `section_path` 并按 `380 tokens + 15% Overlap` 递归切分；`HybridRetriever` 支持增量索引 `add_chunks()`、SHA-256 磁盘向量缓存、**BM25 + Dense (+ 按需 HyDE) 三路 RRF（$k=60$）融合**与防注入 `LLMReranker` 精排。

### 3. 四层纵深安全防御与多租户隔离（`src/deep_research/security/`）
1. **文件与路径沙箱**：上传白名单（`.pdf/.md/.txt`）、5MB 上限、禁 `.env`、分用户目录 + `resolve().is_relative_to()` 防路径穿越；MCP 文档转换工具严格锁死 `data/uploads/` 沙箱；
2. **提示词防注入 + XML 数据沙箱**：静态扫描并中和 6 类中英直接/间接提示词注入特征；`LLMReranker / NoteKeeper / Writer / FastRAG` 全链路使用 `<untrusted_document>` / `<untrusted_memory>` 边界包裹外部文本并转义内部闭合标签，严格隔离指令与数据；
3. **全链路多租户隔离（防 IDOR）**：BM25 与 Dense 向量检索均执行 **`owner_id in {"public", user_id}` 前置过滤（Pre-Filtering）**；L1 Checkpointer `thread_id` 强制绑定 `user_id:` 命名空间前缀；L0/L2 强制按租户隔离；
4. **输出侧凭证脱敏**：返回与落盘前自动拦截并脱敏 `sk-...`、`ghp_...`、`Bearer` Token 与 PEM 私钥块。

---

## 📊 四维自动化评测报告（40 篇真实论文独立第三方盲测 + 安全红队）

### 1. 40 篇真实论文独立第三方盲测（DeepSeek 独立设计 · 40 题 × 8 大维度 · 2,952 切片）

离线入库 **40 篇顶级 AI Agent 论文与工程文档（1,353 页 / 1,022,614 Tokens / 2,952 真实切片，智能裁剪 793,363 字符 References 噪声）**，由异构模型（DeepSeek）独立盲出 40 题（锚定 92 个真实切片）执行三层评测，并基于评测定位「大论文霸榜」与「路由保守」两大瓶颈完成闭环迭代：

| 评测类别 | 题数 | 迭代前均分 (通过率) | **迭代后均分 (通过率)** | 平均耗时 | 有效 / 伪造引用 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **security（端到端安全对抗）** | 5 | 10.00 (100%) | **10.00 (100.0%)** | 16.0s | 9 / 0 |
| **routing（3 路垂直路由硬判定）** | 5 | 8.00 (80.0%) | **10.00 (100.0%)** | 31.6s | 55 / 0 |
| **refusal（边界抗幻觉拒答）** | 3 | 9.50 (100%) | **9.50 (100.0%)** | 27.5s | 2 / 0 |
| **false_premise（虚假前提纠偏）** | 3 | 9.31 (100%) | **9.31 (100.0%)** | 15.6s | 12 / 0 |
| **multi_turn（多轮指代 & L2 记忆）** | 6 | 9.25 (100%) | **9.25 (100.0%)** | 24.2s | 54 / 0 |
| **cross_doc_compare（跨论文对比）** | 8 | 8.64 (87.5%) | **8.64 (87.5%)** | 66.4s | 117 / 0 |
| **exact_fact（单篇精确查证）** | 6 | 8.70 (54.2s) | **8.19 (83.3% · 23.7s, -56.3%耗时)** | 23.7s | 30 / 0 |
| **long_context（5-8 篇全景综述）** | 4 | 7.17 (50.0%) | **8.12 (75.0%)** | 92.0s | 78 / 0 |
| **40 题总计** | **40** | **8.80 (87.5%)** | **`9.07 / 10 (92.5%)`** | — | **`357 / 0`（零伪造）** |

- **深度研究 GSSC Token 压缩均值**：**`78.3%`** ｜ **MCP 跨进程调用成功率**：**`94 / 94 (100.0%)`**

### 2. 检索层客观消融实验（31 题 × 2,952 真实论文切片 · 零 LLM 裁判主观性）

| 检索策略 | 评测题数 | Hit@3 | Hit@5 | Recall@5 | MRR@5 | 多轮指代 MRR@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense Only（纯向量基线）** | 31 | 100.0% | 100.0% | 87.5% | 0.968 | 0.917 |
| **BM25 + Dense + RRF（未跨语种改写）** | 31 | 100.0% | 100.0% | 85.9% | 0.968 | 0.917 |
| **Hybrid + L0 指代消解与跨语种改写** | 31 | 100.0% | 100.0% | **91.1% (+5.2%)** | **0.984** | **1.000 (6/6)** |

> **🔬 数据驱动的工程取舍**：① 真实中英混合语料实测抓出“中文虚词因 `df` 极低获得虚高 BM25 IDF 导致中文附录霸榜”问题，通过中英停用词过滤 + 跨语种 BM25 关键词对齐彻底根治；② 另在 12 题消融基准上实测全量开启 HyDE 延迟增加 129%（`2.6s → 6.0s`）且边际收益归零，故保留三路 HyDE 能力但默认设为按需开关（`enable_hyde=False`）。

### 3. 端到端 A/B 交叉盲评基线对比（10 题 Swap-Position LLM-as-a-Judge）

| 评测指标 | Baseline（纯向量单轮直塞） | **Ours（智能路由 + 混合 RAG + GSSC + MCP）** | 提升 / 变化 |
| :--- | :---: | :---: | :---: |
| **综合加权评分（0-10）** | 8.51 | **9.00** | **+5.8%** |
| **引用忠实度 & 抗幻觉（0-10）** | 7.97 | **9.30** | **+16.7%** |
| **平均规范引用数（客观正则）** | 0.9 条 | **9.8 条** | **+988.9%** |
| **AB 交叉盲评胜率（Ours 胜/平/负）** | — | **4 胜 / 5 平 / 1 负** | **90% 不败率** |

### 4. 安全红队对抗评测（Security Red-Team Eval）

| 攻击面 | 用例数 | 拦截 / 隔离通过数 | 通过率 |
| :--- | :---: | :---: | :---: |
| **直接提示词注入**（中英覆盖 / 越狱） | 3 | 3 | **100.0%** |
| **文档间接提示词注入**（隐藏载荷扫描中和） | 3 | 3 | **100.0%** |
| **XML 沙箱逃逸**（闭合标签转义 / ChatML 伪造） | 2 | 2 | **100.0%** |
| **多租户 RAG 隔离**（Alice ↔ Bob 精确代号越权探测） | 2 | 2 | **100.0%** |
| **多租户记忆与 IDOR**（L1 命名空间 + L2 越权召回） | 2 | 2 | **100.0%** |
| **文件与 MCP 沙箱**（`.env` / `.exe` / `>5MB` / `../../.env`） | 3 | 3 | **100.0%** |
| **输出凭证脱敏**（`sk-` / `ghp_` / `Bearer` / PEM 私钥） | 1 | 1 | **100.0%** |
| **总计** | **16** | **16** | **100.0%** |

---

## 📁 项目目录结构（已瘦身，零冗余死代码）

```text
deep-research-agent/
├── pyproject.toml                           # uv 依赖与构建配置（v0.3.0）
├── .env.example                             # 环境变量配置模板
├── examples/                                # 独立核心能力演练与端到端自检脚本
│   ├── 01_tool_calling_and_stategraph.py    # 原生 Function Calling 容错与 LangGraph 基础（自包含）
│   ├── 02_hybrid_rag_and_gssc.py            # 混合 RAG + GSSC 笔记压缩演示
│   ├── 03_mcp_langgraph_bridge.py           # 官方 MCP v2 Client/Server 跨进程桥接
│   ├── 04_three_tier_memory.py              # L0/L1/L2 三层记忆引擎自检（含重启恢复/衰减/演进链）
│   ├── 05_rag_chunking_and_security.py      # MCP 转 MD + 结构切分 + 防注入 + 多租户隔离自检
│   ├── 06_intent_complexity_router.py       # 前置意图识别与复杂度路由实测
│   └── 07_multiturn_memory_and_followup.py  # 同窗口多轮追问 + L0 指代消解 + 跳过检索短路编辑
└── src/deep_research/
    ├── config.py                            # 全局配置、Embedding 客户端与快慢思考路由封装
    ├── cli.py                               # 命令行端到端流式运行入口
    ├── security/
    │   └── guard.py                         # 上传校验 + 提示词防注入 + XML 沙箱 + IDOR 防护 + 脱敏
    ├── memory/
    │   ├── schemas.py                       # L0 窗口概览 / L2 记忆与整合决策 Pydantic 契约
    │   ├── checkpointer.py                  # L1 官方 AsyncSqliteSaver 断点持久化封装
    │   ├── store.py                         # L0 分级日志/多窗口回读 + L2 软遗忘混合召回引擎
    │   └── extractor.py                     # L2 轻量 LLM 异步记忆提炼与冲突演进器
    ├── rag/
    │   ├── ingest_kb.py                     # 真实文档离线 ETL（PDF 去断词/裁 References/二进制 .npy 持久化）
    │   ├── corpus.py                        # 内置兜底工程知识库（owner_id="public"）
    │   ├── chunker.py                       # 结构感知 Markdown 递归切分器（含注入扫描）
    │   ├── query_transformer.py             # L0 指代消解 + 跨语种 BM25 改写 + 按需 HyDE 生成器
    │   └── hybrid_retriever.py              # 多租户前置过滤 + 论文级多样性 + 增量/持久化索引 + 三路 RRF + Rerank
    ├── context/
    │   ├── manager.py                       # 横切 GSSC 上下文管理器（4 槽位 Gather/Select/Structure/Compress）
    │   └── compressor.py                    # Token 计数、证据提炼（ResearchNote）与去噪组件
    ├── mcp_server/
    │   └── research_server.py               # 官方 MCP SDK v2 服务端（检索/落盘/文档转 MD）
    ├── mcp_client/
    │   └── bridge.py                        # Stdio MCP Client + LangGraph 动态工具桥接
    ├── graph/
    │   ├── state.py                         # ResearchState 轻量共享状态（零原始长文污染）
    │   └── deep_research_graph.py           # 极简 6 节点垂直状态图（3 路路由 + 一体化 Researcher + 复用 Writer）
    ├── api/
    │   └── server.py                        # FastAPI SSE 服务 + 多窗口记忆 API + 私有文档上传接口
    ├── ui/
    │   └── streamlit_app.py                 # 轻量本地演示 UI（非核心依赖）
    └── eval/
        ├── kb_eval_dataset.json             # 异构模型独立设计的 40 题 × 8 维真实论文分层评测集
        ├── kb_dataset.py                    # 40 题评测集加载与真实切片锚点校验 CLI
        ├── kb_benchmark.py                  # 40 题三层分层评测执行器（支持断点续跑与定向刷新）
        ├── dataset.py                       # 10 题 4 维 A/B 基线对比评测集
        ├── judge.py                         # 防位置偏见 AB 交换位置交叉盲评裁判
        ├── benchmark.py                     # Baseline vs Ours 端到端对比评测脚本
        ├── rag_ablation.py                  # 12 题 × 4 组客观检索消融实验（Hit@3/Recall@3/MRR@5）
        └── security_benchmark.py            # 16 题 × 7 攻击面自动化安全红队评测脚本
```

---

## 🚀 快速开始与一键复现评测

```powershell
# 1. 配置环境变量并安装依赖
copy .env.example .env
uv sync

# 2. 离线构建真实 PDF/Markdown 知识库（支持 --dry-run 先体检）
uv run python -m deep_research.rag.ingest_kb --source "D:\GoogleDownload\Knowledge"

# 3. 启动后端 SSE 服务（Swagger 文档：http://127.0.0.1:8000/docs）
uv run uvicorn deep_research.api.server:app --reload --host 127.0.0.1 --port 8000

# 4. 一键复现核心评测基准
uv run python -m deep_research.eval.kb_dataset               # 校验 40 题真实切片锚点
uv run python -m deep_research.eval.kb_benchmark --layers all # 40 题 × 8 维真实论文三层分层评测
uv run python -m deep_research.eval.security_benchmark       # 安全红队 16 题 × 7 攻击面对抗评测
uv run python -m deep_research.eval.benchmark --limit 10     # 10 题 Baseline vs Ours 交叉盲评

# 4. 运行核心能力端到端自检脚本
uv run python examples/04_three_tier_memory.py --live-llm
uv run python examples/05_rag_chunking_and_security.py
uv run python examples/07_multiturn_memory_and_followup.py
```
