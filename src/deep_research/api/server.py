"""Day 5 核心模块 A：FastAPI + Pydantic + SSE（Server-Sent Events）流式研究服务。

面试高频工程亮点（全都在这份 160 行代码里真实落地）：
1. Lifespan 启动预热：服务启动时一次性构建并缓存 HybridRetriever 向量索引到 app.state，
   避免每次用户请求都重复调用 Embedding API 浪费钱和延迟；
2. Pydantic 请求/响应强校验：非法请求（如 topic 太短、max_revisions 越界）自动返回标准 HTTP 422；
3. SSE 流式推送（text/event-stream）：封装 Day 4 的 stream_deep_research()，每跑完一个 LangGraph 节点
   就立刻推送进度卡片，彻底解决长耗时 Agent 白屏与反向代理网关超时问题；
4. 反缓冲响应头：显式设置 Cache-Control: no-cache 与 X-Accel-Buffering: no，防止 Nginx 攒包卡住流式输出。

启动方式（在项目根目录）：
    uv sync
    uv run uvicorn deep_research.api.server:app --reload --host 127.0.0.1 --port 8000

启动后访问交互式 Swagger 文档：
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from deep_research.config import settings
from deep_research.graph.deep_research_graph import (
    create_default_retriever,
    run_deep_research,
    stream_deep_research,
)

logger = logging.getLogger("deep_research.api")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
NOTES_DIR = PROJECT_ROOT / "outputs" / "notes"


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
        description="可选会话 ID（用于 LangGraph Checkpointer 追踪）",
    )


class HealthResponse(BaseModel):
    status: str
    chat_model: str
    embedding_model: str
    retriever_ready: bool


class ResearchSyncResponse(BaseModel):
    topic: str
    plan: list[str]
    draft_report: str
    saved_report_path: str
    metrics: dict[str, Any]


class NoteItem(BaseModel):
    filename: str
    size_bytes: int


# ============================================================================
# 2. Lifespan 生命周期管理（服务启动时预热混合检索索引，关闭时清理）
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("正在预热 HybridRetriever（BM25 + 向量索引）...")
    try:
        # 放进线程中初始化，不阻塞 ASGI 事件循环
        app.state.retriever = await asyncio.to_thread(create_default_retriever)
        logger.info("HybridRetriever 预热完成，已缓存到 app.state.retriever！")
    except Exception as exc:
        logger.warning("启动预热索引失败（将在首次请求时重试）: %s", exc)
        app.state.retriever = None
    yield
    app.state.retriever = None


app = FastAPI(
    title="DeepResearch Agent API",
    description="基于 LangGraph + 混合 RAG + GSSC 上下文工程 + MCP 的自动化深度研究流式服务",
    version="0.1.0",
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
# 3. 路由定义（跟 Day 3 MCP 装饰器一样，本质是 URL -> 处理函数的路由表）
# ============================================================================

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """健康检查：确认模型配置与检索索引是否就绪。"""
    return HealthResponse(
        status="ok",
        chat_model=settings.model_name,
        embedding_model=settings.embedding_model,
        retriever_ready=getattr(app.state, "retriever", None) is not None,
    )


@app.get("/api/notes", response_model=list[NoteItem], tags=["Notes"])
async def list_saved_notes() -> list[NoteItem]:
    """列出已通过 MCP Server 落盘保存在 outputs/notes/ 的历史研究报告。"""
    if not NOTES_DIR.exists():
        return []
    files = sorted(NOTES_DIR.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [NoteItem(filename=p.name, size_bytes=p.stat().st_size) for p in files]


@app.post("/api/research/stream", tags=["Research"])
async def research_stream(req: ResearchRequest) -> StreamingResponse:
    """核心 SSE 流式研究接口：每完成一个 LangGraph 节点立刻向前端推送进度事件。"""

    async def event_generator() -> AsyncIterator[str]:
        retriever = getattr(app.state, "retriever", None)
        try:
            async for evt in stream_deep_research(
                req.topic,
                max_revisions=req.max_revisions,
                thread_id=req.thread_id,
                retriever=retriever,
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
    final_state = await run_deep_research(
        req.topic,
        max_revisions=req.max_revisions,
        thread_id=req.thread_id,
        retriever=retriever,
    )
    return ResearchSyncResponse(
        topic=req.topic,
        plan=final_state.get("plan", []),
        draft_report=final_state.get("draft_report", ""),
        saved_report_path=final_state.get("saved_report_path", ""),
        metrics=final_state.get("metrics", {}),
    )
