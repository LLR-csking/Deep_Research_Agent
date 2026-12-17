"""查询转换器（QueryTransformer）：L0 滑动窗口指代消解 + 检索式改写 + 可开关 HyDE。

核心工程原则：
1. 多轮指代消解靠「时间局部性」（读取 L0 最近 N 轮历史窗口 + 轻量 LLM 重写为独立完整问题），
   绝不靠向量检索去捞代词（因为“它 / 这个报错”本身没有固定语义向量）；
2. 单轮首问（无历史窗口）时指代消解零 LLM 开销直接透传；
3. HyDE（Hypothetical Document Embeddings，根据假设性答案召回）仅送入 Dense 向量通道，
   绝不污染 BM25 精确关键词通道，避免猜测数字破坏报错码/专有名词的精确匹配。
"""

from __future__ import annotations

import json
import logging
import re

from pydantic import BaseModel, Field, ValidationError

from deep_research.config import chat_complete_text

logger = logging.getLogger("deep_research.rag.query_transformer")


def _strip_json_fences(raw: str) -> str:
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL).strip()


class _CorefResult(BaseModel):
    standalone_query: str = Field(..., min_length=1, description="指代消解后的独立完整表述")
    resolved_coreference: bool = Field(default=False, description="是否实际替换了代词或补全了省略主语")


class TransformedQuery(BaseModel):
    """检索前查询增强结果：分别服务于 BM25、Dense-Query 与 Dense-HyDE 三路召回。"""

    original_query: str
    standalone_query: str
    bm25_query: str
    hyde_passage: str = ""
    resolved_coreference: bool = False


class _TransformPayload(BaseModel):
    standalone_query: str = Field(..., min_length=1)
    bm25_query: str = Field(..., min_length=1)
    hyde_passage: str = Field(default="")
    resolved_coreference: bool = Field(default=False)


class QueryTransformer:
    """多轮指代消解、检索式改写与 HyDE 假设性答案生成器。"""

    def __init__(self, *, temperature: float = 0.1) -> None:
        self.temperature = temperature

    def resolve_coreference(self, query: str, history_text: str) -> tuple[str, bool]:
        """基于当前窗口 L0 最近历史窗口做指代消解（无历史时 0 延迟直接透传）。"""
        clean_q = (query or "").strip()
        if not clean_q or not (history_text or "").strip():
            return clean_q, False

        system_prompt = (
            "你是多轮对话指代消解器。请根据【最近对话历史】，将【用户当前消息】中的代词（如“它”“这个”“上面那个”“刚才的报错”）"
            "或省略主语补全为脱离上下文也能独立理解的完整表达。\n"
            "严格规则：\n"
            "1. 保持用户原有意图不变：如果用户在要求改写/精简/翻译上一轮回复（如“把它精简成 3 条”），请保留“精简/改写上一轮关于 XX 的回答”这一编辑意图；\n"
            "2. 严禁擅自篡改或删掉原有报错码、版本号、技术代号（如 ERR-4092、GSSC-2025）；\n"
            "3. 如果当前消息本身已经完全独立清晰（如开启了全新无关话题或纯闲聊），原样输出并设 resolved_coreference=false；\n"
            "4. 严格输出合法 JSON（不要 Markdown 围栏）：\n"
            '{"standalone_query": "...", "resolved_coreference": true}'
        )
        user_prompt = f"【最近对话历史】\n{history_text}\n\n【用户当前消息】\n{clean_q}"
        try:
            raw = chat_complete_text(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature,
                reasoning_effort="low",
            )
            parsed = _CorefResult.model_validate(json.loads(_strip_json_fences(raw)))
            return parsed.standalone_query.strip(), parsed.resolved_coreference
        except (json.JSONDecodeError, ValidationError, Exception) as exc:
            logger.warning("多轮指代消解解析失败，保留原始 query: %s", exc)
            return clean_q, False

    def transform_for_retrieval(
        self,
        query: str,
        *,
        history_text: str = "",
        enable_hyde: bool = False,
    ) -> TransformedQuery:
        """一次轻量调用同时完成：指代消解 + BM25 关键词提炼 + 可选 HyDE 假设性答案生成。"""
        clean_q = (query or "").strip()
        if not clean_q:
            return TransformedQuery(
                original_query="",
                standalone_query="",
                bm25_query="",
                hyde_passage="",
                resolved_coreference=False,
            )

        hyde_instruction = (
            "3. hyde_passage：针对 standalone_query 写一段 80~140 字的专业陈述式“假设性参考文档片段”（包含可能出现在技术文档中的核心术语与机制描述，用于跨越问句与文档的语义风格鸿沟）。\n"
            if enable_hyde
            else "3. hyde_passage：直接输出空字符串 \"\"。\n"
        )
        system_prompt = (
            "你是混合检索查询优化器（Query Rewriter & HyDE）。请将用户输入改写为适合检索的字段：\n"
            "1. standalone_query：结合对话历史（如有）消解代词后的标准、完整语义查询句；\n"
            "2. bm25_query：提炼出 4-12 个高信息量检索关键词（用空格分隔），**必须原封不动保留所有报错码、英文缩写与技术代号**（如 ERR-4092、GSSC-2025、RRF、BM25、MCP），剔除口语停用词；"
            "若问题使用中文提问且可能涉及英文技术论文/文档，请同步补齐核心术语的英文关键词（例如“时序知识图谱”补上 `temporal knowledge graph`），实现跨语种 BM25 对齐；\n"
            f"{hyde_instruction}"
            "严格输出合法 JSON（不要 Markdown 围栏）：\n"
            '{"standalone_query": "...", "bm25_query": "...", "hyde_passage": "...", "resolved_coreference": false}'
        )
        hist_block = f"【最近对话历史】\n{history_text}\n\n" if (history_text or "").strip() else ""
        user_prompt = f"{hist_block}【待检索查询】\n{clean_q}"

        try:
            raw = chat_complete_text(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature,
                reasoning_effort="low",
            )
            parsed = _TransformPayload.model_validate(json.loads(_strip_json_fences(raw)))
            return TransformedQuery(
                original_query=clean_q,
                standalone_query=parsed.standalone_query.strip() or clean_q,
                bm25_query=parsed.bm25_query.strip() or clean_q,
                hyde_passage=parsed.hyde_passage.strip() if enable_hyde else "",
                resolved_coreference=parsed.resolved_coreference,
            )
        except (json.JSONDecodeError, ValidationError, Exception) as exc:
            logger.warning("QueryTransformer 解析失败，降级使用原始 query: %s", exc)
            return TransformedQuery(
                original_query=clean_q,
                standalone_query=clean_q,
                bm25_query=clean_q,
                hyde_passage="",
                resolved_coreference=False,
            )
