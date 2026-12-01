"""Day 2 双实战演练：
实验 1：BM25 vs 纯向量 vs RRF 混合融合 + Rerank 精排（用两个“反杀案例”直观看到各自盲区）
实验 2：GSSC 上下文工程（筛选去噪 -> 结构化笔记压缩 -> Token 预算与 U 型注意力编排）

运行方式（在项目根目录）：
    uv sync
    uv run python -m deep_research.day2_demo
"""

from __future__ import annotations

from deep_research.config import settings
from deep_research.context.compressor import ContextCompressor, ResearchNote, count_tokens
from deep_research.rag.hybrid_retriever import DocumentChunk, HybridRetriever, LLMReranker


def build_demo_corpus() -> list[DocumentChunk]:
    """构造 10 篇贴近真实 Agent/RAG 工程的知识库（含专有报错码、语义改写、冗长噪声段落）。"""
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
                "标准处置三步法：1）在 Gather 阶段开启单段硬截断开关 per_chunk_token_cap=450；"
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
                "各位同事大家好，欢迎阅读本季度 AI 工程效能周报！首先祝贺大家在上一季度顺利完成了多项交付，咖啡机也已经换了新豆子，欢迎去茶水间体验。"
                "言归正传，我们在复盘自动化深度研究（DeepResearch）项目时发现一个严重瓶颈：当研究任务超过 6 轮网页搜索后，"
                "如果把每次搜索返回的数千字网页原文全部原封不动堆进对话历史 messages，不到 5 轮就会消耗超过 30,000 tokens，"
                "不仅单次调用费用暴涨 5 倍，而且大量网页导航栏、广告词和重复观点严重稀释了模型的推理注意力（业内称为 Context Rot 上下文腐烂）。"
                "我们在第 3 次架构迭代中引入了「结构化外部笔记（Structured ResearchNote）」机制：每完成一个子问题检索，"
                "立刻由专门的 NoteKeeper 节点把原始网页压缩成 200 tokens 以内的结构化结论 + 带方括号 [Doc-ID] 的关键证据，"
                "原文立刻丢弃（或归档到外部存储），只把精炼后的笔记写入 LangGraph State。"
                "实测显示，这套 GSSC 压缩方案让长程研究任务的平均输入 Token 消耗下降了 68%，引用幻觉率从 24% 降至 7%。"
                "最后提醒大家本周五下午四点有团建羽毛球活动，记得在群里接龙报名哦！"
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
            title="MCP（Model Context Protocol）通信协议简介",
            content=(
                "MCP 是由 Anthropic 提出的开放协议，旨在用统一标准连接 AI 应用（Host/Client）与外部数据源及工具服务（Server），"
                "解决 M 个模型对接 N 个工具产生 M×N 重复适配的痛点。MCP 定义了 Tools、Resources、Prompts 三大原语，支持本地 Stdio 与远程 SSE/Streamable HTTP 传输。"
            ),
            source="mcp_intro.md",
        ),
        DocumentChunk(
            doc_id="Doc-10",
            title="Agent 工具安全与防死循环设计",
            content=(
                "生产环境下的 Agent 工具必须经过 Pydantic 参数校验，并在运行时用 try/except 捕获异常转换为带修复建议的 Observation 返回模型触发自愈。"
                "同时应在图编排中设置双层防死循环阀门：状态计数软熔断（到达上限路由至兜底总结节点）+ recursion_limit 硬熔断。"
            ),
            source="agent_safety.md",
        ),
    ]


def print_stage_comparison(retriever: HybridRetriever, query: str) -> list:
    """并排打印：纯 BM25 vs 纯向量 vs RRF + Rerank，零黑盒透视每一层效果！"""
    print(f"\n>>> 查询 Query：{query}")

    bm25_hits = retriever.search_bm25(query, top_k=3)
    vec_hits = retriever.search_vector(query, top_k=3)
    hybrid_hits = retriever.search(query, top_k=3, recall_k=6, use_rerank=True)

    print("  [1] 纯 BM25 Top-3：")
    if not bm25_hits:
        print("      （无任何词面命中！）")
    for rank, (doc_id, score) in enumerate(bm25_hits, start=1):
        title = retriever._chunk_map[doc_id].title
        print(f"      #{rank} [{doc_id}] (BM25={score:.2f}) {title}")

    print("  [2] 纯向量检索 Top-3：")
    for rank, (doc_id, score) in enumerate(vec_hits, start=1):
        title = retriever._chunk_map[doc_id].title
        print(f"      #{rank} [{doc_id}] (Cosine={score:.4f}) {title}")

    print("  [3] 混合召回 (BM25+向量+RRF) + Rerank 精排 Top-3：")
    for rank, hit in enumerate(hybrid_hits, start=1):
        print(
            f"      #{rank} [{hit.chunk.doc_id}] "
            f"(BM25排名={hit.bm25_rank}, 向量排名={hit.vector_rank}, "
            f"RRF={hit.rrf_score:.4f}, Rerank={hit.rerank_score}) "
            f"{hit.chunk.title}"
        )
        if hit.rerank_reason:
            print(f"          └─ 精排理由：{hit.rerank_reason}")

    return hybrid_hits


def run_day2_experiments() -> None:
    print("=" * 76)
    print(
        f"Day 2 实战初始化 | Chat 模型: {settings.model_name} | Embedding 模型: {settings.embedding_model}"
    )
    print("=" * 76)

    corpus = build_demo_corpus()
    reranker = LLMReranker(temperature=0.0)
    retriever = HybridRetriever(reranker=reranker, rrf_k=60, embed_batch_size=8)

    print(f"\n正在对 {len(corpus)} 篇文档构建 BM25 倒排索引 + Dense 向量索引...")
    retriever.index(corpus)
    print("索引构建完成！\n")

    # ------------------------------------------------------------------
    # 实验 1：双反杀对比（专有报错码 vs 零词面重合语义改写）
    # ------------------------------------------------------------------
    print("=" * 76)
    print("实验 1：BM25 vs 纯向量 vs 混合 RRF + Rerank（亲眼看懂两路互补）")
    print("=" * 76)

    # 案例 A：精确报错码/代号 —— 考验 BM25 的精确命中能力
    print_stage_comparison(
        retriever,
        "代号 GSSC-2025 出现异常码 ERR-4092 时，标准处置步骤是什么？",
    )

    # 案例 B：几乎零关键词重合的口语改写 —— 考验向量语义召回 + Rerank 精排
    print_stage_comparison(
        retriever,
        "大模型读很长的输入材料时，为什么经常把夹在正中间的关键事实给忽略掉？",
    )

    # ------------------------------------------------------------------
    # 实验 2：GSSC 上下文工程闭环（Select 去噪 -> Compress 笔记 -> Structure 预算编排）
    # ------------------------------------------------------------------
    print("\n" + "=" * 76)
    print("实验 2：GSSC 上下文工程（筛选去噪 + 结构化笔记压缩 + Token 预算与 U 型编排）")
    print("=" * 76)

    sub_q = "长程 DeepResearch Agent 为什么会遇到上下文腐烂？外部笔记机制带来了什么量化收益？"
    raw_hits = retriever.search(sub_q, top_k=5, recall_k=8, use_rerank=True)

    compressor = ContextCompressor(temperature=0.1)

    # Step S (Select)：剔除低分噪声文档
    selected_hits = compressor.select_hits(raw_hits, min_rerank_score=5.0, max_items=3)
    print(f"\n[Select 筛选去噪] 精排返回 {len(raw_hits)} 篇 -> 过滤掉低分噪声后保留 {len(selected_hits)} 篇：")
    for h in selected_hits:
        print(f"  - [{h.chunk.doc_id}] Rerank={h.rerank_score} | {h.chunk.title}")

    # Step C (Compress)：把带寒暄/羽毛球团建噪声的长原文压缩成高密度结构化 ResearchNote
    note_1: ResearchNote = compressor.compress_to_note(sub_question=sub_q, hits=selected_hits)
    print("\n[Compress 结构化笔记压缩效果]")
    print(
        f"  原始素材 Token: {note_1.raw_tokens} -> 压缩后笔记 Token: {note_1.compressed_tokens} "
        f"（节省 {note_1.saved_ratio * 100:.1f}% Token！）"
    )
    print("\n" + note_1.to_markdown())

    # 再快速构造一条补充笔记，演示多笔记场景下的 U 型编排 + Token 预算硬保护
    hits_2 = retriever.search("RRF 为什么不用分数直接相加？", top_k=2, recall_k=5, use_rerank=True)
    note_2 = compressor.compress_to_note(
        sub_question="多路召回中为什么要用 RRF 而不是分数直接相加？",
        hits=compressor.select_hits(hits_2, min_rerank_score=4.0, max_items=2),
    )

    # Step S (Structure)：按严格 Token 预算拼装最终送给 Writer 节点的 Prompt 上下文
    budget = 650
    final_context, used_tokens, dropped = compressor.build_context_window(
        research_goal="系统梳理工业级 RAG 与长程 Agent 上下文工程的核心优化方法",
        notes=[note_1, note_2],
        token_budget=budget,
        latest_critique="请确保报告中保留具体的量化数据（如 Token 降幅与幻觉率变化）及方括号引用来源。",
    )
    print(f"\n[Structure 最终上下文编排] 预算={budget} tokens | 实际使用={used_tokens} tokens | 裁剪笔记数={dropped}")
    print("-" * 76)
    print(final_context)
    print("-" * 76)


if __name__ == "__main__":
    run_day2_experiments()
