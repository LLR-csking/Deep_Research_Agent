"""共享本地工程知识库（供 Day 2 混合检索、Day 4 DeepResearch 与 Day 6 评测统一复用）。"""

from __future__ import annotations

from deep_research.rag.hybrid_retriever import DocumentChunk


def get_default_knowledge_corpus() -> list[DocumentChunk]:
    """返回 14 篇涵盖 Agent / LangGraph / RAG / Context Engineering / MCP / Eval 的高质量工程文档。"""
    return [
        DocumentChunk(
            doc_id="Doc-01",
            title="RAG 基础流程与常见分块策略",
            content=(
                "在构建企业级 RAG 系统时，第一步通常是对 PDF、Markdown 或网页文档进行切分（Chunking）。"
                "常见的策略包括固定长度切分、递归字符切分（RecursiveCharacterTextSplitter）以及基于语义相似度的动态切分。"
                "一般推荐每个块大小控制在 300~600 tokens，并保留 10%~15% 的重叠（Overlap）以防止关键句子在边界处被截断。"
                "此外，在系统落地初期，很多团队会忽略文档元信息（如标题、章节路径、发布时间）的保留，导致检索命中片段后缺少上下文背景。"
            ),
            source="rag_handbook.md",
        ),
        DocumentChunk(
            doc_id="Doc-02",
            title="Lost in the Middle 与 U 型注意力曲线",
            content=(
                "斯坦福大学论文《Lost in the Middle》通过大量实验发现：当大语言模型的输入提示词变得非常长时，"
                "模型对信息的提取准确率呈现出明显的「U 型曲线」特征——处于输入最开头（Primacy Bias）和最末尾（Recency Bias）的证据最容易被准确利用；"
                "而排布在长上下文正中段的关键证据，即使白纸黑字写在那儿，准确率也会骤降 20%~30% 以上。"
                "因此，上下文工程在拼装 Prompt 时，应把最高相关度结论和当前最新反思要求分别放在首尾，并坚决剔除无关冗余段落。"
            ),
            source="context_engineering_paper.md",
        ),
        DocumentChunk(
            doc_id="Doc-03",
            title="RRF 倒数排名融合原理与参数 k=60",
            content=(
                "在多路召回架构中，BM25 基于词频与逆文档频率（TF-IDF 变体）算出的相关性分数没有固定上限（可能是 0 到 25 不等），"
                "而稠密向量检索算出的余弦相似度位于 [-1, 1] 区间。若直接把两者分数相加，量纲差异会导致结果被 BM25 彻底主导。"
                "RRF（Reciprocal Rank Fusion）通过只使用「排名名次」而非原始分值来融合：score(d) = sum(1 / (k + rank_i(d)))。"
                "经典论文推荐常数 k=60，它能平滑第 1 名与第 2 名的极端差距，同时奖励在多路召回中同时表现稳定的文档。"
            ),
            source="hybrid_search_guide.md",
        ),
        DocumentChunk(
            doc_id="Doc-04",
            title="GSSC-2025 上下文网关故障排查手册",
            content=(
                "【内部运维排障记录】在 2025 年升级的代号 GSSC-2025 上下文压缩网关中，若日志频繁抛出异常码 ERR-4092，"
                "根因通常是上游单篇网页抓取超过 16,000 tokens 且触发了 JSON 截断，导致 NoteKeeper 解析失败。"
                "标准处置三步法：1）在 Gather 阶段开启单段硬截断开关 per_chunk_token_cap=1200；"
                "2）将网关重试退避上限设为 2 次；3）触发兜底抽取式摘要（Extractive Fallback）并上报监控指标 gssc_err_4092_total。"
                "注意：不要通过单纯调大 max_tokens 来掩盖 ERR-4092，否则会引发下游 Token 成本雪崩。"
            ),
            source="ops_runbook_2025.md",
        ),
        DocumentChunk(
            doc_id="Doc-05",
            title="通用 HTTP 500 与 API 超时排查指南",
            content=(
                "当 Agent 调用外部搜索或大模型 API 遇到 500 Internal Server Error、502 Bad Gateway 或请求超时（Timeout）时，"
                "应首先检查 API Key 配额是否耗尽、网络代理是否稳定以及服务商状态页是否公告维护。"
                "工程代码层面必须设置合理的请求超时时间（例如 connect=5s, read=30s），配合指数退避重试，并将最终错误包装成可读的 ToolMessage 反馈给大模型。"
            ),
            source="api_troubleshooting.md",
        ),
        DocumentChunk(
            doc_id="Doc-06",
            title="两阶段检索：Bi-Encoder 双塔召回 vs Cross-Encoder 交叉精排",
            content=(
                "工业级 RAG 普遍采用「粗排召回 + 精排重排」两阶段架构。第一阶段 Bi-Encoder（如 BGE、Qwen Embedding）将问题和文档分别独立编码为向量，"
                "文档向量可离线预计算并存入向量库，在线检索仅需毫秒级矩阵点积，适合从百万文档中快速捞出 Top-50；"
                "缺陷是问题与文档在编码期间零交互，丢失细粒度词级对齐。"
                "第二阶段 Cross-Encoder（如 bge-reranker-v2-m3）或 Listwise LLM Reranker 将 [Query, Doc] 拼接在一起输入模型做全注意力交互，"
                "精度极高但计算慢，因此只对初筛后的 Top-10~20 候选文档做精排，兼顾召回速度与 Top-3 准确率。"
            ),
            source="two_stage_retrieval.md",
        ),
        DocumentChunk(
            doc_id="Doc-07",
            title="长程 Agent 记忆污染与外部笔记（Note Tool）设计",
            content=(
                "我们在复盘自动化深度研究（DeepResearch）项目时发现一个严重瓶颈：当研究任务超过 6 轮网页搜索后，"
                "如果把每次搜索返回的数千字网页原文全部原封不动堆进对话历史 messages，不到 5 轮就会消耗超过 30,000 tokens，"
                "不仅单次调用费用暴涨 5 倍，而且大量网页导航栏、广告词和重复观点严重稀释了模型的推理注意力（业内称为 Context Rot 上下文腐烂）。"
                "引入「结构化外部笔记（Structured ResearchNote）」机制后：每完成一个子问题检索，"
                "立刻由专门的 NoteKeeper 节点把原始网页压缩成 250 tokens 以内的结构化结论 + 带方括号 [Doc-ID] 的关键证据，"
                "原文立刻丢弃，只把精炼后的笔记写入 LangGraph State。"
                "实测显示，这套 GSSC 压缩方案让长程研究任务的平均输入 Token 消耗下降了 60%~68%，引用幻觉率从 24% 降至 7%。"
            ),
            source="engineering_weekly_q3.md",
        ),
        DocumentChunk(
            doc_id="Doc-08",
            title="LangGraph Checkpointer 持久化与人工审批",
            content=(
                "LangGraph 通过 Checkpointer（如 MemorySaver、SqliteSaver、PostgresSaver）在每个节点（Superstep）执行完成后保存一份 State 快照。"
                "除了按 thread_id 支持多轮对话记忆，Checkpointer 还为生产系统带来三大关键能力："
                "故障断点续传（节省重复调用 Token）、Human-in-the-Loop 高危操作前暂停等待人工审批，以及线上问题的时间旅行回滚调试。"
            ),
            source="langgraph_notes.md",
        ),
        DocumentChunk(
            doc_id="Doc-09",
            title="MCP（Model Context Protocol）通信协议与三大原语",
            content=(
                "MCP 是由 Anthropic 提出的开放协议，将 M 个模型对接 N 个工具的 M×N 重复适配统一为 M+N。"
                "MCP 架构分三层：Host（宿主应用）、Client（宿主内 1:1 会话，负责 JSON-RPC 通信）、Server（暴露能力的独立服务）。"
                "三大原语按控制权严格分工：Tools（Model-controlled，模型自主调用执行动作）、Resources（App/User-controlled，按 URI 读取只读背景数据）、"
                "Prompts（User-controlled，服务端托管的标准化提示词模板）。"
                "传输层支持本地子进程 Stdio（注意 Server 绝不能向 stdout 写 print，日志必须走 stderr）和远程 Streamable HTTP/SSE。"
            ),
            source="mcp_intro.md",
        ),
        DocumentChunk(
            doc_id="Doc-10",
            title="Agent 工具安全与双层防死循环设计",
            content=(
                "生产环境下的 Agent 工具必须经过 Pydantic 参数校验，并在运行时用 try/except 捕获异常转换为带修复建议的 Observation 返回模型触发自愈。"
                "对于工具数量超过 50~100 个的系统，可采用 Tool Retrieval（工具 RAG）动态按语义召回 Top-K 工具，避免 Token 暴涨和注意力稀释。"
                "防死循环应设置双层阀门：状态计数软熔断（如 revision_count >= max_revisions 时优雅路由至兜底输出节点）+ recursion_limit 硬熔断。"
            ),
            source="agent_safety.md",
        ),
        DocumentChunk(
            doc_id="Doc-11",
            title="MCP vs A2A vs Agent Skills 生态互补定位",
            content=(
                "在 2025~2026 年的 Agent 工程生态中，MCP、A2A 与 Agent Skills 分别解决三个正交切面的问题，属于互补关系："
                "1）MCP 解决纵向「单 Agent ↔ 工具/数据源」接入标准化，工具 Schema 对模型透明；"
                "2）A2A（Agent2Agent）解决横向「多 Agent 跨框架/跨厂商协作」，通过公开 Agent Card 发现能力、基于 Task 生命周期委派长任务且保持内部执行不透明；"
                "3）Agent Skills 把领域 SOP、脚本与模板封装在 SKILL.md 文件夹中，采用「渐进式披露（Progressive Disclosure）」按需加载，大幅节省上下文 Token。"
            ),
            source="agent_ecosystem_2026.md",
        ),
        DocumentChunk(
            doc_id="Doc-12",
            title="Workflow 与 Agent 的核心差异及选型原则",
            content=(
                "Workflow（确定性工作流）的执行路径在编码阶段就已预先写死（如固定 DAG 流水线），优点是成本可控、结果可预测、延迟低，适合规则明确的批处理任务；"
                "Agent（自主智能体）由大模型根据环境反馈动态决定下一步调用什么工具、循环几轮、何时终止，适合开放式探索与复杂多跳推理。"
                "工业界最佳实践往往不是非此即彼，而是「确定性骨架 + 局部自主性」的混合架构（如用 LangGraph 固定 Planner→Researcher→Writer→Reflector 主骨架，允许局部按质量动态循环补查）。"
            ),
            source="workflow_vs_agent.md",
        ),
        DocumentChunk(
            doc_id="Doc-13",
            title="LLM-as-a-Judge 自动化评测与常见偏见治理",
            content=(
                "针对开放式研究报告，传统 BLEU/ROUGE 指标无法衡量事实忠实度与推理深度，工业界普遍采用 LLM-as-a-Judge 进行多维度打分（如覆盖度、引用忠实度、结构清晰度）。"
                "但评审模型存在三大典型偏见：1）位置偏见（Position Bias，偏爱排在前面的回答）；2）长度偏见（Verbosity Bias，偏爱更长但注水的回答）；"
                "3）自我偏好（Self-Enhancement Bias，偏好同家族模型生成的输出）。"
                "工程治理手段包括：AB 交换位置交叉盲评（Swap-Position）、引入明确的评分 Rubric 细则与扣分项、以及用更强或异构模型充当裁判。"
            ),
            source="agent_evaluation.md",
        ),
        DocumentChunk(
            doc_id="Doc-14",
            title="FastAPI SSE 流式输出与异步并发提速实践",
            content=(
                "深度研究类 Agent 单次完整执行耗时通常在 15~60 秒，如果采用普通同步 HTTP 接口，用户会长时间白屏甚至触发网关超时。"
                "标准后端方案是采用 FastAPI + StreamingResponse 输出 SSE（Server-Sent Events，text/event-stream），结合 LangGraph 的 astream 异步迭代，"
                "每跑完一个节点就实时向前端推送进度事件（规划完成 → 检索完成 → 压缩笔记 → 写作完成 → 反思通过）。"
                "同时，对多个互不依赖的子问题检索可使用 asyncio.gather 并发执行，能将多跳检索总延迟降低 40%~60%。"
            ),
            source="fastapi_sse_guide.md",
        ),
    ]
