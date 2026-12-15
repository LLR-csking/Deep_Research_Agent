"""FastAPI + Pydantic + SSE（Server-Sent Events）异步流式研究服务。

核心工程设计：
1. Lifespan 启动预热：服务启动时一次性构建并缓存 HybridRetriever 向量索引到 app.state，
   避免每次用户请求都重复调用 Embedding API 增加延迟与成本；
2. Pydantic 请求/响应强校验：非法请求自动返回标准 HTTP 422；
3. SSE 流式推送（text/event-stream）：封装 stream_deep_research()，每跑完一个 LangGraph 节点
   即实时推送进度卡片，避免长耗时任务白屏与反向代理网关超时；
4. 反缓冲响应头与断连止损：显式设置 Cache-Control: no-cache 与 X-Accel-Buffering: no，
   并在客户端断开时捕获 asyncio.CancelledError 立即中止下游协程。

启动方式：
    uv run uvicorn deep_research.api.server:app --reload --host 127.0.0.1 --port 8000

交互式 Swagger 文档：
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from deep_research.config import settings
from deep_research.graph.deep_research_graph import (
    create_default_retriever,
    run_deep_research,
    stream_deep_research,
)
from deep_research.mcp_client.bridge import MCPToolBridge
from deep_research.mcp_server.research_server import convert_file_to_markdown_text
from deep_research.memory import (
    ConversationLogEntry,
    ConversationSummary,
    MemoryRecord,
    MemoryScope,
    MemoryType,
    ThreeTierMemoryStore,
)
from deep_research.rag.chunker import StructureAwareMarkdownChunker
from deep_research.security.guard import (
    sanitize_identifier,
    validate_and_resolve_upload_path,
)

logger = logging.getLogger("deep_research.api")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
NOTES_DIR = PROJECT_ROOT / "outputs" / "notes"
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"


# ============================================================================
# 1. Pydantic 请求 / 响应契约模型（FastAPI 自动做参数校验 + 生成 Swagger 文档）
# ============================================================================

class ResearchRequest(BaseModel):
    topic: str = Field(
        ...,
        min_length=4,
        max_length=300,
        description="需要深度研究的问题或技术课题（4~300 字符）",
        examples=["对比 MCP、A2A 与 Agent Skills，并说明如何结合混合 RAG 构建生产级 Agent"],
    )
    max_revisions: int = Field(
        default=1,
        ge=0,
        le=2,
        description="Reflector 最多允许打回 Researcher 补查的轮次（0~2，防死循环软熔断）",
    )
    thread_id: str | None = Field(
        default=None,
        description="可选会话 ID（用于 L1 SQLite Checkpointer 断点追踪与 L0 分级日志）",
    )
    user_id: str = Field(
        default="default_user",
        min_length=1,
        max_length=64,
        description="用户 ID（用于 L0/L2 多租户隔离与个性化记忆召回）",
    )
    team_id: str | None = Field(
        default=None,
        max_length=64,
        description="可选团队 ID（启用团队级共享记忆召回）",
    )
    enable_memory: bool = Field(
        default=True,
        description="是否启用 v2.0 三层持久化记忆引擎（L0/L1/L2）",
    )
    force_mode: Literal["auto", "deep_research", "fast_rag"] = Field(
        default="auto",
        description="执行路由模式：auto=前置3路垂直路由(direct_context/simple_rag/deep_research)；deep_research=强制多跳深度研究；fast_rag=强制单跳极速混合检索",
    )
    enable_hyde: bool = Field(
        default=False,
        description="是否开启三路 HyDE（假设性答案向量召回）增强；默认按消融实验结果按需开启",
    )


class HealthResponse(BaseModel):
    status: str
    chat_model: str
    embedding_model: str
    retriever_ready: bool
    memory_ready: bool


class MemoryCreateRequest(BaseModel):
    content: str = Field(..., min_length=2, max_length=500, description="原子化长期记忆内容")
    scope: MemoryScope = Field(default="user", description="记忆作用域：user / team / agent")
    memory_type: MemoryType = Field(default="semantic", description="记忆类型：semantic / episodic")
    importance: float = Field(default=0.75, ge=0.0, le=1.0, description="重要度 0~1")
    ttl_days: int | None = Field(default=None, ge=1, le=3650, description="可选软归档过期天数")


class UserMemoryOverview(BaseModel):
    user_id: str
    l0_log_count: int
    recent_logs: list[ConversationLogEntry]
    active_memories: list[MemoryRecord]
    superseded_memories: list[MemoryRecord]
    archived_memories: list[MemoryRecord]


class ResearchSyncResponse(BaseModel):
    topic: str
    plan: list[str]
    draft_report: str
    saved_report_path: str
    metrics: dict[str, Any]


class NoteItem(BaseModel):
    filename: str
    size_bytes: int


class DocumentUploadResponse(BaseModel):
    filename: str
    owner_id: str
    converter_mode: str
    total_chunks: int
    total_tokens: int
    injection_warnings: list[str]
    sample_doc_ids: list[str]


class IndexedDocumentItem(BaseModel):
    owner_id: str
    source: str
    doc_title: str
    chunk_count: int
    sample_doc_id: str


# ============================================================================
# 2. Lifespan 生命周期管理（服务启动时预热混合检索索引，关闭时清理）
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("正在预热 HybridRetriever（BM25 + 向量索引）与三层持久化记忆库...")
    app.state.memory_store = ThreeTierMemoryStore()
    try:
        # 放进线程中初始化，不阻塞 ASGI 事件循环
        app.state.retriever = await asyncio.to_thread(create_default_retriever)
        logger.info("HybridRetriever 预热完成，已缓存到 app.state.retriever！")
    except Exception as exc:
        logger.warning("启动预热索引失败（将在首次请求时重试）: %s", exc)
        app.state.retriever = None
    yield
    app.state.retriever = None
    app.state.memory_store = None


app = FastAPI(
    title="DeepResearch Agent API",
    description="基于 LangGraph + 混合 RAG + GSSC 上下文工程 + 三层持久化记忆 + MCP 的自动化深度研究流式服务",
    version="0.2.0",
    lifespan=lifespan,
)

# 允许本地前端页面（Streamlit / 浏览器调试）跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _format_sse(event_name: str, payload: dict[str, Any]) -> str:
    """按 W3C Server-Sent Events 标准拼接单帧报文（必须以双换行 \\n\\n 结尾）。"""
    data_json = json.dumps(payload, ensure_ascii=False, default=str)
    return f"event: {event_name}\ndata: {data_json}\n\n"


# ============================================================================
# 3. 路由定义
# ============================================================================

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """健康检查：确认模型配置、检索索引与三层记忆库是否就绪。"""
    return HealthResponse(
        status="ok",
        chat_model=settings.model_name,
        embedding_model=settings.embedding_model,
        retriever_ready=getattr(app.state, "retriever", None) is not None,
        memory_ready=getattr(app.state, "memory_store", None) is not None,
    )


def _get_memory_store() -> ThreeTierMemoryStore:
    store = getattr(app.state, "memory_store", None)
    if store is None:
        store = ThreeTierMemoryStore()
        app.state.memory_store = store
    return store


@app.get("/api/memory/{user_id}", response_model=UserMemoryOverview, tags=["Memory"])
async def get_user_memory(user_id: str) -> UserMemoryOverview:
    """查看指定用户的 L0 原始对话日志计数与 L2 长期记忆全景（active / superseded / archived）。"""
    store = _get_memory_store()
    await asyncio.to_thread(store.expire_stale_memories)
    all_memories = await asyncio.to_thread(
        store.list_memories,
        owner_id=user_id,
        include_inactive=True,
    )
    recent_logs = await asyncio.to_thread(store.get_recent_logs, user_id, limit=10)
    log_count = await asyncio.to_thread(store.count_logs, user_id)

    return UserMemoryOverview(
        user_id=user_id,
        l0_log_count=log_count,
        recent_logs=recent_logs,
        active_memories=[m for m in all_memories if m.status == "active"],
        superseded_memories=[m for m in all_memories if m.status == "superseded"],
        archived_memories=[m for m in all_memories if m.status == "archived"],
    )


@app.post("/api/memory/{user_id}", response_model=MemoryRecord, tags=["Memory"])
async def add_user_memory(user_id: str, req: MemoryCreateRequest) -> MemoryRecord:
    """手动向 L2 写入一条长期记忆（便于用户主动定制偏好或调试召回效果）。"""
    store = _get_memory_store()
    owner_id = "global" if req.scope == "agent" else user_id
    return await asyncio.to_thread(
        store.add_memory,
        owner_id=owner_id,
        content=req.content,
        scope=req.scope,
        memory_type=req.memory_type,
        importance=req.importance,
        ttl_days=req.ttl_days,
    )


@app.post("/api/memory/{user_id}/{memory_id}/archive", tags=["Memory"])
async def archive_user_memory(user_id: str, memory_id: int) -> dict[str, Any]:
    """软遗忘归档单条记忆（状态转为 archived，绝不物理删除）。"""
    store = _get_memory_store()
    ok = await asyncio.to_thread(store.archive_memory, memory_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"未找到可归档的 active 记忆: id={memory_id}")
    return {"status": "archived", "user_id": user_id, "memory_id": memory_id}


@app.get(
    "/api/conversations/{user_id}",
    response_model=list[ConversationSummary],
    tags=["Memory"],
)
async def list_user_conversations(user_id: str, limit: int = 20) -> list[ConversationSummary]:
    """列出指定用户的所有历史对话窗口（按 conversation_id 聚合，利用 L0 联合索引）。"""
    store = _get_memory_store()
    safe_uid = sanitize_identifier(user_id, default="default_user")
    return await asyncio.to_thread(store.list_conversations, safe_uid, limit=max(1, min(limit, 50)))


@app.get(
    "/api/conversations/{user_id}/{conversation_id}",
    response_model=list[ConversationLogEntry],
    tags=["Memory"],
)
async def get_conversation_history(
    user_id: str,
    conversation_id: str,
    limit: int = 50,
) -> list[ConversationLogEntry]:
    """读取指定对话窗口的完整历史消息（支持跨窗口隔离与刷新恢复）。"""
    store = _get_memory_store()
    safe_uid = sanitize_identifier(user_id, default="default_user")
    return await asyncio.to_thread(
        store.get_conversation_window,
        safe_uid,
        conversation_id,
        limit=max(1, min(limit, 200)),
    )


@app.get("/api/notes", response_model=list[NoteItem], tags=["Notes"])
async def list_saved_notes() -> list[NoteItem]:
    """列出已通过 MCP Server 落盘保存在 outputs/notes/ 的历史研究报告。"""
    if not NOTES_DIR.exists():
        return []
    files = sorted(NOTES_DIR.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [NoteItem(filename=p.name, size_bytes=p.stat().st_size) for p in files]


@app.post("/api/docs/upload", response_model=DocumentUploadResponse, tags=["Documents"])
async def upload_private_document(
    file: UploadFile = File(..., description="支持 .pdf / .md / .txt，最大 5MB"),
    user_id: str = Form(default="default_user", description="文档归属用户 ID（多租户隔离）"),
    use_mcp_converter: bool = Form(default=True, description="优先通过 MCP Server 转换工具统一转为 Markdown"),
) -> DocumentUploadResponse:
    """上传私有文档 -> 安全校验 -> MCP 统一转 Markdown -> 结构感知递归切分 -> 动态增量入库。"""
    raw_bytes = await file.read()
    safe_uid = sanitize_identifier(user_id, default="default_user")
    try:
        saved_path = validate_and_resolve_upload_path(
            UPLOADS_DIR,
            user_id=safe_uid,
            filename=file.filename or "",
            size_bytes=len(raw_bytes),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    saved_path.write_bytes(raw_bytes)
    rel_path = saved_path.relative_to(PROJECT_ROOT).as_posix()

    # 1. 文档格式统一归一化为 Markdown（优先走 MCP 子进程隔离解析重依赖）
    converter_mode = "mcp:convert_document_to_markdown"
    markdown_text = ""
    if use_mcp_converter:
        try:
            async with MCPToolBridge() as mcp_bridge:
                mcp_res = await mcp_bridge._require_session().call_tool(
                    "convert_document_to_markdown",
                    arguments={"file_path": rel_path},
                )
                is_err = getattr(mcp_res, "is_error", getattr(mcp_res, "isError", False))
                if not is_err:
                    markdown_text = "\n".join(
                        getattr(b, "text", str(b)) for b in mcp_res.content
                    ).strip()
        except Exception as exc:
            logger.warning("MCP 文档转换异常，已降级为本地解析器: %s", exc)

    if not markdown_text:
        converter_mode = "local_fallback_converter"
        markdown_text = await asyncio.to_thread(convert_file_to_markdown_text, saved_path)

    if not markdown_text.strip():
        raise HTTPException(status_code=400, detail="文档未能提取到有效文本内容（可能是纯扫描图片 PDF）。")

    # 2. 内置结构感知递归切分 + 间接提示词注入消毒 + 绑定 owner_id
    chunker = StructureAwareMarkdownChunker(chunk_size_tokens=380, chunk_overlap_tokens=60)
    report = chunker.chunk_markdown(
        markdown_text,
        doc_title=saved_path.stem,
        source=f"upload://{safe_uid}/{saved_path.name}",
        owner_id=safe_uid,
    )

    # 3. 增量追加进 HybridRetriever（仅向量化新增切片，不重建公共库）
    retriever = getattr(app.state, "retriever", None)
    if retriever is None:
        retriever = await asyncio.to_thread(create_default_retriever)
        app.state.retriever = retriever
    await asyncio.to_thread(retriever.add_chunks, report.chunks)

    return DocumentUploadResponse(
        filename=saved_path.name,
        owner_id=safe_uid,
        converter_mode=converter_mode,
        total_chunks=report.total_chunks,
        total_tokens=report.total_tokens,
        injection_warnings=report.injection_warnings,
        sample_doc_ids=[c.doc_id for c in report.chunks[:5]],
    )


@app.get("/api/docs/{user_id}", response_model=list[IndexedDocumentItem], tags=["Documents"])
async def list_user_documents(user_id: str) -> list[IndexedDocumentItem]:
    """查看指定用户可见的知识库文档（公共库 public + 该用户私有文档，绝不泄露他人文档）。"""
    retriever = getattr(app.state, "retriever", None)
    if retriever is None:
        return []
    safe_uid = sanitize_identifier(user_id, default="default_user")
    items = retriever.list_documents(user_id=safe_uid)
    return [IndexedDocumentItem(**item) for item in items]


@app.post("/api/research/stream", tags=["Research"])
async def research_stream(req: ResearchRequest) -> StreamingResponse:
    """核心 SSE 流式研究接口：每完成一个 LangGraph 节点立刻向前端推送进度事件。"""

    async def event_generator() -> AsyncIterator[str]:
        retriever = getattr(app.state, "retriever", None)
        memory_store = _get_memory_store() if req.enable_memory else None
        try:
            async for evt in stream_deep_research(
                req.topic,
                max_revisions=req.max_revisions,
                thread_id=req.thread_id,
                user_id=req.user_id,
                team_id=req.team_id,
                force_mode=req.force_mode,
                enable_hyde=req.enable_hyde,
                retriever=retriever,
                memory_store=memory_store,
                enable_memory=req.enable_memory,
            ):
                yield _format_sse(evt["event"], evt)
        except asyncio.CancelledError:
            # 前端主动刷新或关闭页面时优雅中断，避免后端继续空跑烧 Token
            logger.info("客户端断开 SSE 连接，已停止研究任务: topic=%s", req.topic[:30])
            raise
        except Exception as exc:
            logger.exception("SSE 流式研究执行异常")
            yield _format_sse("error", {"event": "error", "message": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # 生产环境关键头：禁止 Nginx 等反向代理缓冲流式字节，保证前端毫秒级实时收到！
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/research", response_model=ResearchSyncResponse, tags=["Research"])
async def research_sync(req: ResearchRequest) -> ResearchSyncResponse:
    """非流式同步接口（方便在 Swagger /docs 或外部程序一次性获取完整结果）。"""
    retriever = getattr(app.state, "retriever", None)
    memory_store = _get_memory_store() if req.enable_memory else None
    final_state = await run_deep_research(
        req.topic,
        max_revisions=req.max_revisions,
        thread_id=req.thread_id,
        user_id=req.user_id,
        team_id=req.team_id,
        force_mode=req.force_mode,
        retriever=retriever,
        memory_store=memory_store,
        enable_memory=req.enable_memory,
    )
    return ResearchSyncResponse(
        topic=req.topic,
        plan=final_state.get("plan", []),
        draft_report=final_state.get("draft_report", ""),
        saved_report_path=final_state.get("saved_report_path", ""),
        metrics=final_state.get("metrics", {}),
    )
