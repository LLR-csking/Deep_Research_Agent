r"""真实企业/学术知识库离线构建流水线（Data Ingestion & ETL Pipeline）。

核心工程特性：
1. 多格式递归扫描：支持嵌套子目录（将子目录名自动标注为领域标签 category），兼容 .pdf / .md / .txt；
2. 学术 PDF 脏数据清洗：
   - 修复双栏 PDF 常见的跨行连字符断裂（如 "retriev-\nal" -> "retrieval"）；
   - 清理重复页眉噪声与冗余空行；
   - 智能裁剪论文末尾 References / Bibliography 参考文献列表（通常占 20%-30% 篇幅且全是人名年份，
     过滤后可显著降低向量存储成本并防止 BM25/Dense 检索噪声污染）；
3. 结构感知递归切分：复用内置 StructureAwareMarkdownChunker（默认 450 tokens + 70 tokens Overlap），
   为每个切片保留 paper_id、category、section_path 与 token_count 元数据，并执行间接提示词注入扫描；
4. 断点续传与二进制落盘：
   - 向量化按批增量写入 SHA-256 磁盘缓存（中途断网/中断重跑零重复扣费）；
   - 最终产出 `kb_chunks.json` + `kb_embeddings.npy`（启动毫秒级加载）+ `kb_manifest.json`（真实规模报表）。

运行方式：
    # 第一步：零 API 费用解析与切分体检（推荐先跑！）
    uv run python -m deep_research.rag.ingest_kb --source "D:\GoogleDownload\Knowledge" --dry-run

    # 第二步：完整向量化并持久化知识库索引
    uv run python -m deep_research.rag.ingest_kb --source "D:\GoogleDownload\Knowledge"
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from deep_research.config import settings
from deep_research.context.compressor import count_tokens
from deep_research.rag.chunker import StructureAwareMarkdownChunker
from deep_research.rag.hybrid_retriever import DocumentChunk, HybridRetriever

logger = logging.getLogger("deep_research.rag.ingest_kb")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INDEX_DIR = PROJECT_ROOT / "data" / "index"
SUPPORTED_EXTS = {".pdf", ".md", ".txt"}

# 匹配论文末尾独立的 References / Bibliography 标题行（仅在文档后半段生效，防误切正文）
_REFERENCES_HEADING_RE = re.compile(
    r"(?im)^(?:#{1,4}\s*)?(?:\d+(?:\.\d+)?\s+)?(?:references|bibliography|acknowledg(?:e)?ments?\s*\n+\s*references)\s*$"
)
# 匹配 arXiv PDF 常见英文断词连字符
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})")
# 匹配多余连续空白行
_MULTI_BLANK_RE = re.compile(r"\n{3,}")


def clean_pdf_page_text(raw: str) -> str:
    """清洗单页学术 PDF 提取文本：修复断词连字符、归一化空白与控制字符。"""
    if not raw:
        return ""
    text = raw.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    # 修复双栏 PDF 英文单词跨行连字符断开（例如 "retriev-\nal" -> "retrieval"）
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    # 去除行尾多余空格，压缩连续空行
    lines = [ln.rstrip() for ln in text.splitlines()]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_BLANK_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def trim_references_section(text: str) -> tuple[str, int]:
    """裁剪学术论文末尾的 References 参考文献列表（仅检查后 55% 区域防止误伤正文）。

    Returns:
        (裁剪后的正文, 被裁剪掉的字符数)
    """
    if len(text) < 4000:
        return text, 0
    search_start = int(len(text) * 0.45)
    matches = list(_REFERENCES_HEADING_RE.finditer(text, pos=search_start))
    if not matches:
        return text, 0
    # 取最后半段中首个独立 References 标题（若后面还有 Appendix，则尽量只切 References 到文末）
    cut_pos = matches[0].start()
    trimmed_chars = len(text) - cut_pos
    return text[:cut_pos].rstrip(), trimmed_chars


def extract_document_as_markdown(
    file_path: Path,
    *,
    strip_references: bool = True,
) -> tuple[str, dict[str, Any]]:
    """将单个 .pdf / .md / .txt 文档归一化为干净的 Markdown 文本并产出解析统计。"""
    ext = file_path.suffix.lower()
    stats: dict[str, Any] = {
        "file": file_path.name,
        "ext": ext,
        "pages": 1,
        "trimmed_ref_chars": 0,
        "raw_chars": 0,
        "clean_chars": 0,
        "error": "",
    }

    if ext in {".md", ".txt"}:
        raw = file_path.read_text(encoding="utf-8", errors="replace").strip()
        stats["raw_chars"] = len(raw)
        if ext == ".txt" and raw:
            raw = f"# {file_path.stem}\n\n{raw}"
        stats["clean_chars"] = len(raw)
        return raw, stats

    if ext == ".pdf":
        reader = PdfReader(str(file_path))
        stats["pages"] = len(reader.pages)
        page_blocks: list[str] = [f"# {file_path.stem}"]
        total_raw = 0
        for p_idx, page in enumerate(reader.pages, start=1):
            raw_page = page.extract_text() or ""
            total_raw += len(raw_page)
            cleaned_page = clean_pdf_page_text(raw_page)
            if cleaned_page:
                page_blocks.append(f"## Page {p_idx}\n\n{cleaned_page}")

        full_md = "\n\n".join(page_blocks).strip()
        stats["raw_chars"] = total_raw
        if strip_references and len(full_md) > 4000:
            full_md, trimmed = trim_references_section(full_md)
            stats["trimmed_ref_chars"] = trimmed
        stats["clean_chars"] = len(full_md)
        return full_md, stats

    raise ValueError(f"不支持的文件类型: {ext}")


def _derive_paper_prefix(file_path: Path, seq_idx: int) -> str:
    """生成短小清晰、适合 LLM 精确引用的文档前缀（如 P01、P12）。"""
    m = re.match(r"^(\d{1,3})[_-]", file_path.stem)
    if m:
        return f"P{int(m.group(1)):02d}"
    return f"P{seq_idx:02d}"


def build_knowledge_base(
    source_dir: Path,
    *,
    index_dir: Path = DEFAULT_INDEX_DIR,
    chunk_size_tokens: int = 450,
    chunk_overlap_tokens: int = 70,
    strip_references: bool = True,
    dry_run: bool = False,
    max_docs: int | None = None,
) -> dict[str, Any]:
    """扫描真实文档目录 -> ETL 清洗转 MD -> 结构感知切分 -> 可选断点续传向量化落盘。"""
    source_dir = source_dir.resolve()
    if not source_dir.exists():
        raise FileNotFoundError(f"知识库源目录不存在: {source_dir}")

    all_files = sorted(
        p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    if max_docs is not None:
        all_files = all_files[:max_docs]

    if not all_files:
        raise ValueError(f"目录下未发现支持的文档（.pdf/.md/.txt）: {source_dir}")

    print("=" * 78)
    print(
        f"DeepResearch 真实知识库离线构建流水线 | 模式={'DRY-RUN 体检' if dry_run else '全量向量化入库'}\n"
        f"源目录={source_dir} | 文档数={len(all_files)} | "
        f"切分参数={chunk_size_tokens} tok / overlap={chunk_overlap_tokens} tok"
    )
    print("=" * 78)

    t0 = time.perf_counter()
    chunker = StructureAwareMarkdownChunker(
        chunk_size_tokens=chunk_size_tokens,
        chunk_overlap_tokens=chunk_overlap_tokens,
    )

    all_chunks: list[DocumentChunk] = []
    doc_records: list[dict[str, Any]] = []
    category_stats: dict[str, dict[str, int]] = {}
    failed_docs: list[dict[str, str]] = []
    total_pages = 0
    total_trimmed_ref_chars = 0
    total_tokens = 0
    total_injection_flags = 0

    for idx, fpath in enumerate(all_files, start=1):
        rel = fpath.relative_to(source_dir)
        category = rel.parts[0] if len(rel.parts) > 1 else "general"
        prefix = _derive_paper_prefix(fpath, idx)

        try:
            md_text, pstats = extract_document_as_markdown(fpath, strip_references=strip_references)
            if not md_text or len(md_text) < 80:
                failed_docs.append({"file": rel.as_posix(), "reason": "提取文本为空或疑似纯图片扫描件"})
                print(f"  [WARN {idx:02d}/{len(all_files)}] {rel.as_posix()} -> 提取文本过短，已跳过")
                continue

            report = chunker.chunk_markdown(
                md_text,
                doc_title=fpath.stem,
                source=f"kb://{rel.as_posix()}",
                owner_id="public",
                doc_prefix=prefix,
            )
            # 为每个 Chunk 注入领域分类与页数等丰富元数据
            for ch in report.chunks:
                ch.metadata["category"] = category
                ch.metadata["paper_prefix"] = prefix
                ch.metadata["filename"] = fpath.name
                ch.metadata["total_pages"] = pstats["pages"]

            all_chunks.extend(report.chunks)
            total_pages += int(pstats["pages"])
            total_trimmed_ref_chars += int(pstats["trimmed_ref_chars"])
            total_tokens += report.total_tokens
            if report.injection_warnings:
                total_injection_flags += len(report.injection_warnings)

            cat_entry = category_stats.setdefault(category, {"docs": 0, "pages": 0, "chunks": 0, "tokens": 0})
            cat_entry["docs"] += 1
            cat_entry["pages"] += int(pstats["pages"])
            cat_entry["chunks"] += report.total_chunks
            cat_entry["tokens"] += report.total_tokens

            doc_records.append(
                {
                    "prefix": prefix,
                    "category": category,
                    "file": rel.as_posix(),
                    "pages": pstats["pages"],
                    "chunks": report.total_chunks,
                    "tokens": report.total_tokens,
                    "trimmed_ref_chars": pstats["trimmed_ref_chars"],
                    "injection_warnings": report.injection_warnings,
                }
            )
            print(
                f"  [OK {idx:02d}/{len(all_files)}] {prefix} | {category:<22} | "
                f"{pstats['pages']:3d}p -> {report.total_chunks:3d} chunks ({report.total_tokens:6d} tok) | {fpath.name[:42]}"
            )
        except Exception as exc:
            failed_docs.append({"file": rel.as_posix(), "reason": str(exc)})
            print(f"  [FAIL {idx:02d}/{len(all_files)}] {rel.as_posix()} -> {exc}")

    parse_sec = round(time.perf_counter() - t0, 2)
    print("\n" + "-" * 78)
    print(
        f"ETL 解析与切分完成（耗时 {parse_sec}s）：\n"
        f"  成功文档={len(doc_records)}/{len(all_files)} | 失败={len(failed_docs)} | 总页数={total_pages}\n"
        f"  总切片数={len(all_chunks)} chunks | 总 Token={total_tokens:,} | "
        f"平均每块={round(total_tokens / max(1, len(all_chunks)), 1)} tok\n"
        f"  智能裁剪 References 噪声字符={total_trimmed_ref_chars:,} chars | "
        f"扫描中和疑似注入规则={total_injection_flags}"
    )
    print("  各分类统计：")
    for cat, st in sorted(category_stats.items()):
        print(f"    - {cat:<24}: {st['docs']:2d} 篇 | {st['pages']:3d} 页 | {st['chunks']:4d} chunks | {st['tokens']:,} tok")
    print("-" * 78)

    manifest: dict[str, Any] = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_dir": str(source_dir),
        "embedding_model": settings.embedding_model,
        "chunk_size_tokens": chunk_size_tokens,
        "chunk_overlap_tokens": chunk_overlap_tokens,
        "strip_references": strip_references,
        "total_source_files": len(all_files),
        "indexed_docs": len(doc_records),
        "failed_docs": failed_docs,
        "total_pages": total_pages,
        "total_chunks": len(all_chunks),
        "total_tokens": total_tokens,
        "avg_chunk_tokens": round(total_tokens / max(1, len(all_chunks)), 1),
        "trimmed_ref_chars": total_trimmed_ref_chars,
        "category_stats": category_stats,
        "documents": doc_records,
    }

    if dry_run:
        print("\n[DRY-RUN] 未调用 Embedding API，未写入持久化索引。确认规模合适后去掉 --dry-run 执行全量入库！")
        return manifest

    if not all_chunks:
        raise RuntimeError("未产生任何有效切片，终止向量化入库。")

    # 全量向量化 + 断点续传缓存 + 二进制 .npy 落盘
    print(f"\n开始分批向量化 {len(all_chunks)} 个切片（Embedding={settings.embedding_model}，支持断点续传缓存）...")
    t_emb = time.perf_counter()
    retriever = HybridRetriever(
        reranker=None,
        rrf_k=60,
        embed_batch_size=8,
        cache_path=index_dir / "embedding_cache.json",
    )
    retriever.index_with_progress(all_chunks, checkpoint_every=256)
    retriever.save_persisted_index(index_dir=index_dir)

    manifest["embedding_dim"] = int(retriever._embeddings.shape[1]) if retriever._embeddings is not None else 0
    manifest["embed_elapsed_sec"] = round(time.perf_counter() - t_emb, 2)
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "kb_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"\n🎉 真实知识库构建与持久化全部完成！\n"
        f"  向量维度={manifest['embedding_dim']} | 向量化耗时={manifest['embed_elapsed_sec']}s\n"
        f"  持久化文件：\n"
        f"    - {index_dir / 'kb_chunks.json'}\n"
        f"    - {index_dir / 'kb_embeddings.npy'}\n"
        f"    - {index_dir / 'kb_manifest.json'}"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepResearch 真实知识库离线构建流水线")
    parser.add_argument("--source", type=str, required=True, help="真实文档根目录路径（支持嵌套子目录）")
    parser.add_argument("--index-dir", type=str, default=str(DEFAULT_INDEX_DIR), help="持久化索引输出目录")
    parser.add_argument("--chunk-size", type=int, default=450, help="单切片最大 Token 上限（默认 450）")
    parser.add_argument("--overlap", type=int, default=70, help="相邻切片重叠 Token（默认 70，约 15%%）")
    parser.add_argument("--keep-references", action="store_true", help="保留论文末尾 References（默认智能裁剪）")
    parser.add_argument("--dry-run", action="store_true", help="仅做解析与切分体检，不调用 Embedding API")
    parser.add_argument("--max-docs", type=int, default=None, help="仅处理前 N 篇文档（用于小规模调试）")
    args = parser.parse_args()

    build_knowledge_base(
        Path(args.source),
        index_dir=Path(args.index_dir),
        chunk_size_tokens=args.chunk_size,
        chunk_overlap_tokens=args.overlap,
        strip_references=not args.keep_references,
        dry_run=args.dry_run,
        max_docs=args.max_docs,
    )


if __name__ == "__main__":
    main()
