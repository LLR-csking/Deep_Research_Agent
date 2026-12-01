"""Day 2 核心模块 A：工业级两阶段混合检索器（BM25 + Dense Vector + RRF + Rerank）。

设计理念（零黑盒，直接复用进 Day 4 DeepResearch 的 Researcher 节点）：
1. 第一阶段（双路粗排召回）：
   - 稀疏检索（BM25Okapi + jieba 混合分词）：专治报错码、版本号、专有名词精确匹配；
   - 稠密检索（Embedding 向量 + L2 归一化点积余弦相似度）：专治同义改写、语义泛化。
2. 多路融合（RRF 倒数排名融合）：
   - 公式：RRF(d) = sum( weight_i / (k + rank_i(d)) )，默认 k=60；
   - 解决 BM25 无界分数与余弦相似度 [-1, 1] 量纲不统一的问题。
3. 第二阶段（精排 Rerank）：
   - 抽象出 BaseReranker 接口，支持无痛切换 BGE Cross-Encoder / 商业 Rerank API / LLM Listwise Reranker；
   - 默认提供零额外依赖的 LLMReranker（单次请求批量打分 + Pydantic 校验 + 失败回退 RRF 兜底）。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# 静默老版本 jieba 在 Python 3.12+ 下因正则未写 raw string 触发的无害 SyntaxWarning
warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"jieba(\..*)?$")

import jieba
import numpy as np
from pydantic import BaseModel, Field, ValidationError
from rank_bm25 import BM25Okapi

from deep_research.config import chat_complete_text, get_embedding_client, settings

# 静默 jieba 启动时的刷屏加载日志
jieba.setLogLevel(logging.WARNING)


@dataclass
class DocumentChunk:
    """最小可检索文档片段（Chunk）。"""

    doc_id: str
    title: str
    content: str
    source: str = "local_kb"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return f"{self.title}\n{self.content}"


@dataclass
class RetrievalResult:
    """单条检索结果：保留全链路可观测分数，方便调试和 Day 6 评测分析。"""

    chunk: DocumentChunk
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    rerank_reason: str = ""


# 匹配完整技术代号（如 ERR-4092、GSSC-2025、gpt-4o、v2.3）
_TECH_CODE_RE = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)+")
_CLEAN_TOKEN_RE = re.compile(r"^[\w\u4e00-\u9fff-]+$")


def tokenize_mixed(text: str) -> list[str]:
    """中英混合分词器（专治中文无空格 + 英文代号被切碎两大痛点）。

    1. 先提取带连字符/点号的技术代号（如 ERR-4092、GSSC-2025），保留完整词元；
    2. 再用 jieba 搜索引擎模式切分中文与普通英文词，并统一小写、去除纯标点符号。
    """
    tokens: list[str] = []
    # 保留完整技术代号，避免 jieba 把 "ERR-4092" 拆成 ["err", "-", "4092"] 丢失精确度
    for code in _TECH_CODE_RE.findall(text):
        tokens.append(code.lower())

    for tok in jieba.lcut_for_search(text):
        tok = tok.strip().lower()
        if not tok:
            continue
        if _CLEAN_TOKEN_RE.match(tok) and tok != "-":
            tokens.append(tok)
    return tokens


# ============================================================================
# Reranker 抽象接口与默认实现（策略模式：可无痛替换 BGE Cross-Encoder / API）
# ============================================================================

class BaseReranker(ABC):
    """精排器抽象基类。生产中可继承实现 BGE-Reranker 或 Cohere/Jina Rerank API。"""

    @abstractmethod
    def rerank(
        self, query: str, candidates: list[RetrievalResult], top_k: int = 3
    ) -> list[RetrievalResult]:
        raise NotImplementedError


class _RerankItem(BaseModel):
    doc_id: str
    score: float = Field(..., ge=0.0, le=10.0, description="相关性评分，0=完全无关，10=直接精准回答")
    reason: str = Field(default="", description="一句话打分依据")


class _RerankBatchResponse(BaseModel):
    rankings: list[_RerankItem]


class LLMReranker(BaseReranker):
    """基于 LLM Listwise（单次请求批量对比打分）的轻量精排器。

    优势：
    - 一次请求同时看到 Query 与全部候选文档，能做交叉注意力级别的深度语义比对；
    - 复用已有对话模型 Key，无需下载 GB 级本地模型；
    - 若 JSON 解析异常，自动优雅降级保留 RRF 排序，绝不崩溃。
    """

    def __init__(self, temperature: float = 0.0, reasoning_effort: str = "low") -> None:
        self._temperature = temperature
        self._reasoning_effort = reasoning_effort

    def rerank(
        self, query: str, candidates: list[RetrievalResult], top_k: int = 3
    ) -> list[RetrievalResult]:
        if not candidates:
            return []

        docs_block = "\n\n".join(
            f"[{c.chunk.doc_id}] 标题：{c.chunk.title}\n内容：{c.chunk.content[:500]}"
            for c in candidates
        )

        system_prompt = (
            "你是严谨的信息检索精排模型（Reranker）。"
            "请评估每篇候选文档回答用户问题（Query）的相关性，打 0~10 分（10 分表示直接精准命中答案，0 分表示完全无关）。"
            "必须严格输出合法 JSON，格式如下（不要输出任何额外解释或 Markdown 围栏）：\n"
            '{"rankings": [{"doc_id": "文档ID", "score": 9.5, "reason": "简短理由"}]}'
        )
        user_prompt = f"用户问题（Query）：{query}\n\n候选文档列表：\n{docs_block}"

        try:
            raw = chat_complete_text(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self._temperature,
                reasoning_effort=self._reasoning_effort,
            )
            # 容错清理：去掉模型偶尔附带的 ```json ... ``` 包裹
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
            parsed = _RerankBatchResponse.model_validate(json.loads(raw))
            score_map = {item.doc_id: (item.score, item.reason) for item in parsed.rankings}
        except (json.JSONDecodeError, ValidationError, Exception) as exc:
            # 生产级优雅降级：Rerank 偶发异常时回退到 RRF 排序，保障主链路可用
            logging.warning("LLMReranker 解析失败，已回退至 RRF 排序: %s", exc)
            return candidates[:top_k]

        for item in candidates:
            score, reason = score_map.get(item.chunk.doc_id, (0.0, "未在精排结果中返回"))
            item.rerank_score = score
            item.rerank_reason = reason

        # 主序按 rerank_score 降序，同分时按 rrf_score 降序打破平局
        ranked = sorted(
            candidates,
            key=lambda x: (x.rerank_score if x.rerank_score is not None else -1.0, x.rrf_score),
            reverse=True,
        )
        return ranked[:top_k]


# ============================================================================
# 核心类：BM25 + Dense Vector + RRF + Rerank 混合检索器
# ============================================================================

class HybridRetriever:
    """两阶段混合检索器：BM25 + 向量双路召回 -> RRF 融合 -> 可选 Rerank 精排。"""

    def __init__(
        self,
        reranker: BaseReranker | None = None,
        rrf_k: int = 60,
        embed_batch_size: int = 8,
        cache_path: Path | None = None,
    ) -> None:
        self._embed_client = get_embedding_client()
        self._reranker = reranker
        self._rrf_k = rrf_k
        # 千问等 OpenAI 兼容 Embedding 接口通常有单批 <= 10 条限制，分批调用更稳妥
        self._embed_batch_size = embed_batch_size
        default_cache = Path(__file__).resolve().parents[3] / "data" / "index" / "embedding_cache.json"
        self._cache_path = cache_path or default_cache
        self._embed_cache: dict[str, list[float]] = self._load_cache()

        self._chunks: list[DocumentChunk] = []
        self._chunk_map: dict[str, DocumentChunk] = {}
        self._bm25: BM25Okapi | None = None
        self._embeddings: np.ndarray | None = None  # shape: (N, D), L2 单位向量

    def _load_cache(self) -> dict[str, list[float]]:
        if not self._cache_path.exists():
            return {}
        try:
            return json.loads(self._cache_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_cache(self) -> None:
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_text(
                json.dumps(self._embed_cache, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            logging.warning("写入 Embedding 本地缓存失败（不影响主流程）: %s", exc)

    @staticmethod
    def _cache_key(text: str) -> str:
        digest = hashlib.sha256(f"{settings.embedding_model}::{text}".encode("utf-8")).hexdigest()
        return digest

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        """分批调用 Embedding 接口（带本地磁盘缓存防重复扣费）并做 L2 归一化。"""
        keys = [self._cache_key(t) for t in texts]
        missing_indices = [i for i, k in enumerate(keys) if k not in self._embed_cache]

        if missing_indices:
            missing_texts = [texts[i] for i in missing_indices]
            fetched: list[list[float]] = []
            for start in range(0, len(missing_texts), self._embed_batch_size):
                batch = missing_texts[start : start + self._embed_batch_size]
                resp = self._embed_client.embeddings.create(
                    model=settings.embedding_model,
                    input=batch,
                )
                sorted_data = sorted(resp.data, key=lambda d: d.index)
                fetched.extend(item.embedding for item in sorted_data)

            for idx, vec in zip(missing_indices, fetched):
                self._embed_cache[keys[idx]] = vec
            self._save_cache()

        all_vecs = [self._embed_cache[k] for k in keys]
        mat = np.asarray(all_vecs, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return mat / norms

    def index(self, chunks: list[DocumentChunk]) -> None:
        """一次性建立 BM25 倒排索引与稠密向量索引。"""
        if not chunks:
            raise ValueError("待索引的文档列表不能为空。")

        self._chunks = list(chunks)
        self._chunk_map = {c.doc_id: c for c in self._chunks}

        # 1. 构建 BM25 词袋索引
        tokenized_corpus = [tokenize_mixed(c.full_text) for c in self._chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)

        # 2. 构建 L2 归一化向量矩阵
        texts = [c.full_text for c in self._chunks]
        self._embeddings = self._embed_texts(texts)

    def search_bm25(self, query: str, top_k: int = 8) -> list[tuple[str, float]]:
        """第一路召回：纯 BM25 关键词检索。"""
        if self._bm25 is None:
            raise RuntimeError("请先调用 index(chunks) 建立索引后再检索。")
        q_tokens = tokenize_mixed(query)
        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = np.argsort(scores)[::-1][:top_k]
        # 过滤掉完全 0 分（毫无词面重叠）的文档，避免给 RRF 注入无意义噪声
        return [
            (self._chunks[idx].doc_id, float(scores[idx]))
            for idx in ranked_indices
            if scores[idx] > 0
        ]

    def search_vector(self, query: str, top_k: int = 8) -> list[tuple[str, float]]:
        """第二路召回：纯向量余弦相似度检索。"""
        if self._embeddings is None:
            raise RuntimeError("请先调用 index(chunks) 建立索引后再检索。")
        q_vec = self._embed_texts([query])[0]  # shape: (D,)
        # 矩阵和查询向量都已 L2 归一化，点积直接等于余弦相似度！
        scores = self._embeddings @ q_vec
        ranked_indices = np.argsort(scores)[::-1][:top_k]
        return [(self._chunks[idx].doc_id, float(scores[idx])) for idx in ranked_indices]

    def rrf_fuse(
        self,
        bm25_hits: list[tuple[str, float]],
        vector_hits: list[tuple[str, float]],
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
    ) -> list[RetrievalResult]:
        """RRF（Reciprocal Rank Fusion）倒数排名融合。

        为什么不用 BM25 分数 + 向量余弦分数直接相加？
        因为 BM25 分数无上限（可能是 0~20+），而余弦相似度在 [-1, 1]，量纲完全不同；
        RRF 只依赖「排名（rank）」，彻底消除量纲差异，且 k=60 能平滑头部排名抖动。
        """
        merged: dict[str, RetrievalResult] = {}

        for rank, (doc_id, _score) in enumerate(bm25_hits, start=1):
            if doc_id not in merged:
                merged[doc_id] = RetrievalResult(chunk=self._chunk_map[doc_id])
            merged[doc_id].bm25_rank = rank
            merged[doc_id].rrf_score += bm25_weight / (self._rrf_k + rank)

        for rank, (doc_id, _score) in enumerate(vector_hits, start=1):
            if doc_id not in merged:
                merged[doc_id] = RetrievalResult(chunk=self._chunk_map[doc_id])
            merged[doc_id].vector_rank = rank
            merged[doc_id].rrf_score += vector_weight / (self._rrf_k + rank)

        return sorted(merged.values(), key=lambda r: r.rrf_score, reverse=True)

    def search(
        self,
        query: str,
        top_k: int = 3,
        recall_k: int = 8,
        use_rerank: bool = True,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
    ) -> list[RetrievalResult]:
        """执行完整混合检索：BM25 + 向量召回 -> RRF 融合 -> 可选 Rerank 精排。"""
        bm25_hits = self.search_bm25(query, top_k=recall_k)
        vector_hits = self.search_vector(query, top_k=recall_k)
        fused = self.rrf_fuse(
            bm25_hits,
            vector_hits,
            bm25_weight=bm25_weight,
            vector_weight=vector_weight,
        )
        candidates = fused[:recall_k]

        if use_rerank and self._reranker is not None:
            return self._reranker.rerank(query, candidates, top_k=top_k)
        return candidates[:top_k]
