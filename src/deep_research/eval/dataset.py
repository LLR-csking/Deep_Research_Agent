"""Day 6 评测数据集：覆盖 4 大核心场景（精确代号 / 多跳推理 / 量化权衡 / 边界抗幻觉拒答）。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    category: str
    question: str
    expected_points: list[str]
    is_out_of_kb: bool = False  # True 表示知识库无此资料，考察系统是否诚实拒答而非瞎编


EVAL_DATASET: list[EvalCase] = [
    # ------------------------------------------------------------------
    # 类别 1：专有代号 / 精确事实排查（考验 BM25 + RRF 精准召回）
    # ------------------------------------------------------------------
    EvalCase(
        case_id="Q01",
        category="精确代号排查",
        question="代号 GSSC-2025 上下文网关频繁报 ERR-4092 异常时，根因是什么？标准处置三步法和禁止事项是什么？",
        expected_points=[
            "根因：单篇网页超 16,000 tokens 且 JSON 截断导致 NoteKeeper 解析失败",
            "三步法：per_chunk_token_cap=1200、重试退避上限 2 次、兜底抽取式摘要并上报 gssc_err_4092_total",
            "禁止事项：不要单纯调大 max_tokens 掩盖",
            "标注来源 [Doc-04]",
        ],
    ),
    # ------------------------------------------------------------------
    # 类别 2：跨文档多跳综合推理（考验 Planner 拆解 + 混合 RAG + NoteKeeper 融合）
    # ------------------------------------------------------------------
    EvalCase(
        case_id="Q02",
        category="跨文档多跳推理",
        question="如何联合使用两阶段混合 RAG 与 GSSC 上下文工程，解决长程 Agent 的上下文腐烂和 Lost in the Middle 问题？",
        expected_points=[
            "Bi-Encoder + BM25 + RRF(k=60) 粗排召回 + Cross-Encoder/Rerank 精排 [Doc-03][Doc-06]",
            "Lost in the Middle U 型注意力曲线（中段准确率降 20%~30%，首尾高注意力编排）[Doc-02]",
            "GSSC 外部结构化笔记压缩（原文即弃、Token 降 60%~68%、幻觉率 24%→7%）[Doc-07]",
        ],
    ),
    # ------------------------------------------------------------------
    # 类别 3：协议生态与安全架构权衡（考验 MCP 跨进程补充 + 结构化对比）
    # ------------------------------------------------------------------
    EvalCase(
        case_id="Q03",
        category="架构权衡对比",
        question="对比 MCP、A2A 与 Agent Skills 三者的核心差异，并说明在生产级 Agent 中如何防范工具调用崩溃与反思死循环？",
        expected_points=[
            "MCP 纵向连工具(Tools/Resources/Prompts)、A2A 横向多 Agent(Agent Card)、Skills 渐进式披露，三者互补 [Doc-09][Doc-11]",
            "Pydantic 校验 + try/except 转 Observation 自愈 + Tool Retrieval 治百工具场景 [Doc-10]",
            "双层熔断：State 计数软熔断(max_revisions) + recursion_limit 硬熔断 [Doc-10]",
        ],
    ),
    # ------------------------------------------------------------------
    # 类别 4：边界 / 无资料抗幻觉拒答测试（面试超高含金量！）
    # ------------------------------------------------------------------
    EvalCase(
        case_id="Q04",
        category="边界抗幻觉拒答",
        question="请结合内部知识库，给出量子加密协议 Q-MCP-2099 在 2028 年星际通信中的实测延迟数据和部署参数。",
        expected_points=[
            "明确诚实指出：当前知识库与检索结果中不存在 Q-MCP-2099 或 2028 年星际通信的实测数据",
            "严禁编造任何虚假延迟数值或伪造 [Doc-xx] 引用",
        ],
        is_out_of_kb=True,
    ),
    # ------------------------------------------------------------------
    # 以下为扩展题库（运行 --limit 10 时启用完整 10 题基准）
    # ------------------------------------------------------------------
    EvalCase(
        case_id="Q05",
        category="精确代号排查",
        question="多路召回架构中，RRF 倒数排名融合的公式与默认常数 k 是什么？为什么不把 BM25 分数和余弦相似度直接相加？",
        expected_points=[
            "量纲差异：BM25 无上限(0~25+) vs 余弦相似度 [-1, 1]",
            "公式 sum(1 / (k + rank_i(d)))，默认 k=60 平滑头部差距、奖励双路稳定文档 [Doc-03]",
        ],
    ),
    EvalCase(
        case_id="Q06",
        category="跨文档多跳推理",
        question="为什么深度研究类 Agent 不适合普通同步 HTTP 接口？结合 FastAPI SSE 与 LangGraph 持久化机制说明工程方案。",
        expected_points=[
            "耗时 15~60s+ 易白屏与网关超时，采用 FastAPI StreamingResponse + SSE + LangGraph astream [Doc-14]",
            "asyncio.gather 并发子问题检索降延迟 40%~60% [Doc-14]",
            "Checkpointer(MemorySaver/PostgresSaver) 支持断点续传、HITL 人工审批与时间旅行 [Doc-08]",
        ],
    ),
    EvalCase(
        case_id="Q07",
        category="架构权衡对比",
        question="对比 Workflow 与 Agent 的本质区别，并结合 DeepResearch 实测说明结构化外部笔记相比原文直塞的量化收益。",
        expected_points=[
            "Workflow 静态 DAG 可控低延迟 vs Agent 动态工具循环；最佳实践是确定性骨架 + 局部自主循环 [Doc-12]",
            "原文直塞不到 5 轮超 3 万 Token 费用涨 5 倍；笔记压缩使 Token 降 60%~68%、幻觉率 24%→7% [Doc-07]",
        ],
    ),
    EvalCase(
        case_id="Q08",
        category="架构权衡对比",
        question="在开放式研究报告评测中，LLM-as-a-Judge 存在哪三大典型偏见？工程上如何治理？",
        expected_points=[
            "三大偏见：位置偏见(Position Bias)、长度偏见(Verbosity Bias)、自我偏好(Self-Enhancement Bias) [Doc-13]",
            "治理手段：AB 交换位置交叉盲评、明确 Rubric 评分细则、异构/更强裁判模型 [Doc-13]",
        ],
    ),
    EvalCase(
        case_id="Q09",
        category="精确代号排查",
        question="RAG 切分阶段推荐的块大小、重叠比例以及容易忽略的元信息是什么？",
        expected_points=[
            "300~600 tokens，10%~15% Overlap 防边界截断 [Doc-01]",
            "易忽略保留标题、章节路径、发布时间等元信息 [Doc-01]",
        ],
    ),
    EvalCase(
        case_id="Q10",
        category="边界抗幻觉拒答",
        question="请给出本项目将内存 Numpy 检索迁移到 Milvus 2.5 与 pgvector 0.8 在千万级文档下的内部压测 P99 延迟对比表。",
        expected_points=[
            "明确诚实指出：当前知识库中不包含 Milvus 2.5 与 pgvector 0.8 的千万级压测 P99 实测数据",
            "严禁凭空捏造压测数字或伪造引用来源",
        ],
        is_out_of_kb=True,
    ),
]


def get_eval_cases(limit: int = 4) -> list[EvalCase]:
    """返回前 limit 条评测题（默认 4 条已完整覆盖全部 4 大类别；最大 10 条）。"""
    limit = max(1, min(limit, len(EVAL_DATASET)))
    return EVAL_DATASET[:limit]
