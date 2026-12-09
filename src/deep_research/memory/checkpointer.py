"""L1 短期会话状态持久化：基于 LangGraph 官方 AsyncSqliteSaver。

将 v1.0 的纯内存 `MemorySaver` 升级为 SQLite 落盘 Checkpointer：
- 服务进程重启后，同一 `thread_id` 的历史状态快照依然完整可恢复；
- 通过异步上下文管理器安全管理 SQLite 连接生命周期。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT_DB = PROJECT_ROOT / "data" / "memory" / "checkpoints.db"


@asynccontextmanager
async def open_sqlite_checkpointer(
    db_path: str | Path = DEFAULT_CHECKPOINT_DB,
) -> AsyncIterator[AsyncSqliteSaver]:
    """打开并初始化 SQLite Checkpointer（L1 持久化层）。"""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(path)) as checkpointer:
        yield checkpointer
