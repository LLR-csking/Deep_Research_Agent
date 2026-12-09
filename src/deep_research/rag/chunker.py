"""结构感知 Markdown 递归切分器（Structure-Aware Recursive Chunker）。

核心设计：
1. 统一面向归一化后的 Markdown 文本，按标题层级（# / ## / ### / ####）拆分为语义段落，
   并自动维护章节面包屑路径 `section_path`（如 "架构设计 > 混合检索 > 精排策略"），
   同时识别 ``` 代码块围栏，避免把代码注释里的 `#` 误判为标题；
2. 超过 `chunk_size_tokens`（默认 380 tokens）的长段落按“双换行 -> 单换行 -> 中英文句末标点 -> 硬截断”
   递归切分，并保留约 15%（默认 60 tokens）滑动重叠（Overlap），防止跨边界关键数据被截断；
3. 每个切片在入库前自动过一遍间接提示词注入扫描与中和守卫，并绑定多租户 `owner_id`。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from deep_research.context.compressor import count_tokens
from deep_research.rag.hybrid_retriever import DocumentChunk
from deep_research.security.guard import scan_and_sanitize_prompt_injection

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])\s*|(?<=\.)\s+(?=[A-Z\u4e00-\u9fff])")


@dataclass
class ChunkingReport:
    """切分与安全扫描汇总报告（供上传接口返回给前端可视化展示）。"""

    doc_title: str
    owner_id: str
    total_chunks: int
    total_tokens: int
    injection_warnings: list[str] = field(default_factory=list)
    chunks: list[DocumentChunk] = field(default_factory=list)


class StructureAwareMarkdownChunker:
    """面向 Markdown 的结构感知 + Token 预算递归切分器。"""

    def __init__(
        self,
        *,
        chunk_size_tokens: int = 380,
        chunk_overlap_tokens: int = 60,
    ) -> None:
        if chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens 必须小于 chunk_size_tokens。")
        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens

    def _split_by_headings(self, markdown: str, default_title: str) -> list[tuple[str, str]]:
        """按 Markdown 标题切分为 (section_path, section_body) 列表，并保护代码块围栏。"""
        sections: list[tuple[str, str]] = []
        heading_stack: list[tuple[int, str]] = []
        current_lines: list[str] = []
        in_code_block = False

        def _current_path() -> str:
            if not heading_stack:
                return default_title
            return " > ".join(title for _, title in heading_stack)

        def _flush() -> None:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((_current_path(), body))
            current_lines.clear()

        for line in markdown.splitlines():
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code_block = not in_code_block
                current_lines.append(line)
                continue

            if not in_code_block:
                m = _HEADING_RE.match(stripped)
                if m:
                    _flush()
                    level = len(m.group(1))
                    heading_text = m.group(2).strip()
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, heading_text))
                    continue

            current_lines.append(line)

        _flush()
        return sections

    def _tail_overlap_text(self, text: str) -> str:
        """从上一个切片尾部提取约 chunk_overlap_tokens 的上下文作为重叠前缀。"""
        if self.chunk_overlap_tokens <= 0 or not text:
            return ""
        if count_tokens(text) <= self.chunk_overlap_tokens:
            return text.strip()

        # 按词/字符步长从尾部回溯截取，避免截断在无意义空白上
        chars_est = max(20, int(len(text) * (self.chunk_overlap_tokens / max(1, count_tokens(text)))))
        tail = text[-chars_est:]
        while tail and count_tokens(tail) > self.chunk_overlap_tokens:
            tail = tail[max(1, len(tail) // 8) :]
        return tail.strip()

    def _split_oversized_unit(self, text: str) -> list[str]:
        """对超过单块 Token 上限的段落递归按行/句/字符切分。"""
        if count_tokens(text) <= self.chunk_size_tokens:
            return [text.strip()]

        # 先尝试按单行拆，再按句末标点拆
        pieces = [p.strip() for p in text.split("\n") if p.strip()]
        if len(pieces) == 1:
            pieces = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p.strip()]

        # 若单句依然超长，按比例做安全字符硬切分
        if len(pieces) <= 1:
            total_tok = max(1, count_tokens(text))
            step_chars = max(40, int(len(text) * (self.chunk_size_tokens / total_tok) * 0.85))
            return [text[i : i + step_chars].strip() for i in range(0, len(text), step_chars) if text[i : i + step_chars].strip()]

        packed: list[str] = []
        buf = ""
        for piece in pieces:
            if count_tokens(piece) > self.chunk_size_tokens:
                if buf:
                    packed.append(buf.strip())
                    buf = ""
                packed.extend(self._split_oversized_unit(piece))
                continue

            candidate = f"{buf}\n{piece}".strip() if buf else piece
            if count_tokens(candidate) <= self.chunk_size_tokens:
                buf = candidate
            else:
                if buf:
                    packed.append(buf.strip())
                buf = piece
        if buf:
            packed.append(buf.strip())
        return packed

    def _pack_section(self, section_body: str) -> list[str]:
        """将单个章节正文按 Token 预算装填为多个切片，并附加 15% Overlap。"""
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", section_body) if p.strip()]
        units: list[str] = []
        for para in paragraphs:
            if count_tokens(para) <= self.chunk_size_tokens:
                units.append(para)
            else:
                units.extend(self._split_oversized_unit(para))

        raw_chunks: list[str] = []
        buf = ""
        for unit in units:
            candidate = f"{buf}\n\n{unit}".strip() if buf else unit
            if count_tokens(candidate) <= self.chunk_size_tokens:
                buf = candidate
            else:
                if buf:
                    raw_chunks.append(buf)
                # 保留上一段结尾的 overlap，避免跨块语义割裂
                overlap = self._tail_overlap_text(buf)
                if overlap and count_tokens(f"{overlap}\n\n{unit}") <= self.chunk_size_tokens:
                    buf = f"{overlap}\n\n{unit}"
                else:
                    buf = unit
        if buf:
            raw_chunks.append(buf)
        return raw_chunks

    def chunk_markdown(
        self,
        markdown: str,
        *,
        doc_title: str,
        source: str,
        owner_id: str = "public",
        doc_prefix: str | None = None,
    ) -> ChunkingReport:
        """将 Markdown 切分为带多租户标签与安全扫描结果的 DocumentChunk 列表。"""
        clean_md = (markdown or "").strip()
        if not clean_md:
            return ChunkingReport(
                doc_title=doc_title,
                owner_id=owner_id,
                total_chunks=0,
                total_tokens=0,
            )

        short_hash = hashlib.sha256(f"{owner_id}:{source}:{doc_title}".encode("utf-8")).hexdigest()[:4].upper()
        prefix = doc_prefix or f"UserDoc-{short_hash}"

        sections = self._split_by_headings(clean_md, default_title=doc_title)
        chunks: list[DocumentChunk] = []
        all_warnings: set[str] = set()
        total_tokens = 0
        idx = 1

        for section_path, body in sections:
            for piece in self._pack_section(body):
                scan = scan_and_sanitize_prompt_injection(piece, neutralize=True)
                if scan.is_suspicious:
                    all_warnings.update(scan.matched_rules)

                safe_text = scan.sanitized_text
                tok_count = count_tokens(safe_text)
                total_tokens += tok_count

                chunks.append(
                    DocumentChunk(
                        doc_id=f"{prefix}-C{idx:02d}",
                        title=f"{doc_title}（{section_path}）",
                        content=safe_text,
                        source=source,
                        owner_id=owner_id,
                        metadata={
                            "doc_title": doc_title,
                            "section_path": section_path,
                            "chunk_index": idx,
                            "token_count": tok_count,
                            "injection_detected": scan.is_suspicious,
                            "injection_rules": scan.matched_rules,
                        },
                    )
                )
                idx += 1

        return ChunkingReport(
            doc_title=doc_title,
            owner_id=owner_id,
            total_chunks=len(chunks),
            total_tokens=total_tokens,
            injection_warnings=sorted(all_warnings),
            chunks=chunks,
        )
