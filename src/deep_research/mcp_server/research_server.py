"""基于官方 MCP Python SDK v2（MCPServer）的深度研究工具服务端。

工程说明：
- Stdio 模式下，stdout 为 JSON-RPC 通信专用通道，服务端所有运行日志均定向至 sys.stderr，
  避免向标准输出写入非协议字符破坏会话流。

本服务端完整实现 MCP 三大原语：
1. Tools：web_search / save_research_note / read_research_note
2. Resources：notes://index（已落盘研究笔记只读索引）
3. Prompts：research_brief_prompt（标准化研究提示词模板）

独立运行：
    uv run python -m deep_research.mcp_server.research_server
"""

from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path

import httpx
from mcp.server.mcpserver import MCPServer

# 强制将日志导向 stderr，绝对不污染 stdout 的 JSON-RPC 通道
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="[MCP-Server] %(levelname)s: %(message)s",
)
logger = logging.getLogger("deep_research.mcp_server")

# 项目根目录、笔记落盘目录（outputs/notes）与用户上传沙箱目录（data/uploads）
PROJECT_ROOT = Path(__file__).resolve().parents[3]
NOTES_DIR = PROJECT_ROOT / "outputs" / "notes"
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
NOTES_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

# 创建官方 MCP v2 服务端实例（v1 中叫 FastMCP，v2 统一更名为 MCPServer）
mcp = MCPServer("DeepResearch-Tools-Server")

# 内置研究档案库：无外网/无 Tavily Key 时作为稳定兜底数据源，确保本地与面试演示 100% 可用
_FALLBACK_ARCHIVE: list[dict[str, str]] = [
    {
        "title": "MCP（Model Context Protocol）核心架构与传输机制",
        "source": "archive://mcp-architecture",
        "snippet": (
            "MCP 由 Anthropic 提出，类似 AI 世界的 Type-C 接口标准，解决 M 个模型对接 N 个工具导致的 M×N 重复适配。"
            "架构分为三层：Host（宿主应用，如 VS Code/Cursor/Claude Desktop）、Client（宿主内维护 1 对 1 会话的客户端）、"
            "Server（暴露能力的轻量服务）。三大原语为 Tools（执行动作）、Resources（只读数据）、Prompts（模板）。"
            "传输层支持本地子进程 Stdio（零网络延迟）和远程 HTTP/SSE（Streamable HTTP，支持跨机器微服务部署）。"
        ),
    },
    {
        "title": "MCP vs A2A vs Agent Skills 核心区别",
        "source": "archive://mcp-a2a-skills",
        "snippet": (
            "三者定位互补而非替代：1）MCP（Model Context Protocol）解决「单个 Agent 连外部工具和数据源」的纵向接入标准；"
            "2）A2A（Agent2Agent，Google 提出）解决「多个独立 Agent 之间跨框架/跨厂商协同」的横向通信协议，通过 Agent Card 发现彼此能力并委派长任务；"
            "3）Agent Skills（技能包）则是把特定领域的 SOP 工作流、脚本与规范打包成按需加载的 SKILL.md 知识胶囊（渐进式披露，省 Token）。"
        ),
    },
    {
        "title": "DeepResearch 自动化深度研究智能体常见架构",
        "source": "archive://deep-research-pattern",
        "snippet": (
            "现代 DeepResearch Agent 通常采用有向状态图编排五阶段闭环：Planner 将复杂课题拆解为子问题清单；"
            "Researcher 通过 MCP 搜索工具与混合 RAG 获取多源证据；NoteKeeper 利用 GSSC 上下文工程将长文本压缩为带引用溯源的结构化笔记；"
            "Writer 汇总笔记生成报告；Reflector 审查引用完整性与覆盖度，必要时打回补查并受 max_revisions 熔断保护。"
        ),
    },
    {
        "title": "LangGraph 状态图与异步流式执行（astream）",
        "source": "archive://langgraph-async",
        "snippet": (
            "当 LangGraph 挂载异步工具（如通过 Stdio/SSE 调用的 MCP 工具）时，需使用 await graph.ainvoke() 或 async for event in graph.astream() "
            "在 asyncio 事件循环中调度，这样既能无阻塞地等待外部 I/O，也便于在 FastAPI SSE 接口中实时把节点进度推送给前端。"
        ),
    },
]


def _sanitize_filename(filename: str) -> Path:
    """安全路径清洗：防止路径穿越攻击（如恶意传入 ../../secret.txt）。"""
    stem = Path(filename).stem
    safe_stem = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff-]", "_", stem).strip("_")
    if not safe_stem:
        safe_stem = "untitled_note"
    target = (NOTES_DIR / f"{safe_stem}.md").resolve()
    # 二次校验最终绝对路径必须位于 NOTES_DIR 内部
    if not target.is_relative_to(NOTES_DIR.resolve()):
        raise ValueError("非法文件路径：禁止越权访问笔记目录外部！")
    return target


def _search_tavily(query: str, max_results: int) -> list[dict[str, str]]:
    """如果环境变量配了 TAVILY_API_KEY，则走真实 Tavily 联网搜索。"""
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return []
    try:
        resp = httpx.post(
            "https://api.tavily.com/search",
            json={
                "api_key": api_key,
                "query": query,
                "max_results": max_results,
                "search_depth": "basic",
            },
            timeout=8.0,
        )
        resp.raise_for_status()
        data = resp.json()
        return [
            {
                "title": item.get("title", "无标题"),
                "source": item.get("url", "tavily"),
                "snippet": (item.get("content") or "")[:400],
            }
            for item in data.get("results", [])[:max_results]
        ]
    except Exception as exc:
        logger.warning("Tavily 联网搜索失败，将回退至本地研究档案: %s", exc)
        return []


def _search_fallback_archive(query: str, max_results: int) -> list[dict[str, str]]:
    """关键词匹配本地研究档案库（零网络依赖、演示 100% 稳定）。"""
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]{2,}", query)]
    scored: list[tuple[int, dict[str, str]]] = []
    for item in _FALLBACK_ARCHIVE:
        haystack = f"{item['title']} {item['snippet']}".lower()
        score = sum(2 if tok in item["title"].lower() else 1 for tok in tokens if tok in haystack)
        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    if not scored:
        # 若关键词完全未命中，返回前 max_results 条概览避免空结果
        return _FALLBACK_ARCHIVE[:max_results]
    return [item for _, item in scored[:max_results]]


# ============================================================================
# MCP 原语 1：Tools（模型可主动调用的执行动作）
# ============================================================================

@mcp.tool()
def web_search(query: str, max_results: int = 3) -> str:
    """检索互联网或研究知识档案中的技术资料。需要查证 MCP、A2A、Agent Skills、LangGraph 或深度研究相关资料时调用。"""
    max_results = max(1, min(max_results, 5))
    logger.info("收到 web_search 请求: query=%s, max_results=%d", query, max_results)

    results = _search_tavily(query, max_results)
    mode = "Tavily 实时联网"
    if not results:
        results = _search_fallback_archive(query, max_results)
        mode = "本地研究档案（如需联网可在 .env 配置 TAVILY_API_KEY）"

    blocks = [f"【检索通道：{mode}】"]
    for idx, item in enumerate(results, start=1):
        blocks.append(
            f"{idx}. 标题：{item['title']}\n"
            f"   来源：{item['source']}\n"
            f"   摘要：{item['snippet']}"
        )
    return "\n\n".join(blocks)


@mcp.tool()
def save_research_note(filename: str, title: str, content: str) -> str:
    """将整理好的研究笔记持久化保存为本地 Markdown 文件。需要把调研结论落盘保存时调用。"""
    target = _sanitize_filename(filename)
    markdown = f"# {title}\n\n{content.strip()}\n"
    target.write_text(markdown, encoding="utf-8")
    logger.info("已保存研究笔记至: %s", target)
    return f"已成功保存笔记到 outputs/notes/{target.name}（共 {len(markdown)} 字符）。"


def _resolve_upload_file(file_path: str) -> Path:
    """严格将文档转换路径锁死在 data/uploads/ 沙箱内，禁止越权读取 .env 或宿主任意文件。"""
    candidate = Path(file_path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    uploads_root = UPLOADS_DIR.resolve()
    if not resolved.is_relative_to(uploads_root):
        raise ValueError("安全拦截：文档转换工具仅允许读取 data/uploads/ 沙箱目录内的文件！")
    if resolved.name.startswith(".env"):
        raise ValueError("安全拦截：严禁读取任何环境变量配置文件！")
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(f"待转换文件不存在：{resolved.name}")
    return resolved


def convert_file_to_markdown_text(target: Path) -> str:
    """将 .pdf / .md / .txt 统一归一化为标准 Markdown 文本。"""
    ext = target.suffix.lower()
    if ext == ".md":
        return target.read_text(encoding="utf-8", errors="replace").strip()

    if ext == ".txt":
        raw = target.read_text(encoding="utf-8", errors="replace").strip()
        title = target.stem
        return f"# {title}\n\n{raw}" if raw else ""

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(target))
        sections: list[str] = [f"# {target.stem}"]
        for page_idx, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                sections.append(f"## Page {page_idx}\n\n{page_text}")
        return "\n\n".join(sections).strip()

    raise ValueError(f"不支持转换的文件格式：{ext}（仅支持 .pdf / .md / .txt）")


@mcp.tool()
def convert_document_to_markdown(file_path: str) -> str:
    """将用户上传到 data/uploads/ 沙箱中的 PDF、TXT 或 MD 文档统一转换为标准 Markdown 文本。"""
    target = _resolve_upload_file(file_path)
    logger.info("收到 MCP 文档转换请求: file=%s", target.name)
    markdown = convert_file_to_markdown_text(target)
    if not markdown:
        return "（文档解析完成，但未提取到有效文本内容）"
    return markdown


@mcp.tool()
def read_research_note(filename: str) -> str:
    """读取已保存在本地 outputs/notes/ 目录中的研究笔记。需要回顾之前保存的笔记内容时调用。"""
    target = _sanitize_filename(filename)
    if not target.exists():
        existing = [p.name for p in sorted(NOTES_DIR.glob("*.md"))]
        return f"未找到笔记 {target.name}。当前已有笔记列表：{existing or '（空）'}"
    return target.read_text(encoding="utf-8")


# ============================================================================
# MCP 原语 2：Resources（只读上下文数据，由 Host/Client 按 URI 拉取）
# ============================================================================

@mcp.resource("notes://index")
def list_notes_resource() -> str:
    """只读资源：返回当前所有已落盘研究笔记的目录清单。"""
    files = sorted(NOTES_DIR.glob("*.md"))
    if not files:
        return "当前 outputs/notes/ 目录下暂无已保存的研究笔记。"
    lines = ["当前本地研究笔记索引："]
    for path in files:
        size = path.stat().st_size
        lines.append(f"- {path.name} ({size} bytes)")
    return "\n".join(lines)


# ============================================================================
# MCP 原语 3：Prompts（服务端托管的标准化提示词模板）
# ============================================================================

@mcp.prompt()
def research_brief_prompt(topic: str) -> str:
    """提示词模板：指导 Agent 按标准调研流程检索并落盘保存笔记。"""
    return (
        f"请围绕主题「{topic}」完成一次迷你深度调研：\n"
        "1. 必须先调用 web_search 工具检索权威资料；\n"
        "2. 将检索到的要点整理为清晰对比结论，调用 save_research_note 保存成 Markdown 文件；\n"
        "3. 最后用简洁中文向用户汇报核心结论及保存的文件名。"
    )


if __name__ == "__main__":
    # 默认使用 Stdio 传输协议（通过标准输入/输出与 MCP Client 进行 JSON-RPC 通信）
    mcp.run(transport="stdio")
