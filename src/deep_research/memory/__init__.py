"""DeepResearch v2.0 三层持久化记忆引擎（L0 + L1 + L2）。

分层架构：
- L0（原始分级对话日志）：`conversation_logs` 表，按 user_id -> conversation_id -> session_id -> turn_index
  分级存储，杜绝 BigKey，永不物理删除任何用户输入（包括闲聊），满足合规审计与离线数据回溯；
- L1（短期会话断点持久化）：基于 LangGraph 官方 `AsyncSqliteSaver` 落盘到 `data/memory/checkpoints.db`，
  服务重启后仍可按 `thread_id` 无缝恢复状态图；
- L2（软遗忘长期记忆）：`long_term_memories` 表，支持 user/team/agent 多作用域隔离、
  LLM 异步提炼与冲突覆盖演进链（superseded_by）、TTL 归档（archived）以及
  “语义相似度 + 艾宾浩斯时间衰减 + 重要度”三维混合召回与访问再激活。
"""

from deep_research.memory.checkpointer import DEFAULT_CHECKPOINT_DB, open_sqlite_checkpointer
from deep_research.memory.extractor import MemoryConsolidator
from deep_research.memory.schemas import (
    ConversationLogEntry,
    ConversationSummary,
    MemoryConsolidationOp,
    MemoryExtractionBatch,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    MemoryType,
    RecalledMemory,
)
from deep_research.memory.store import DEFAULT_MEMORY_DB, ThreeTierMemoryStore

__all__ = [
    "DEFAULT_CHECKPOINT_DB",
    "DEFAULT_MEMORY_DB",
    "ConversationLogEntry",
    "ConversationSummary",
    "MemoryConsolidationOp",
    "MemoryConsolidator",
    "MemoryExtractionBatch",
    "MemoryRecord",
    "MemoryScope",
    "MemoryStatus",
    "MemoryType",
    "RecalledMemory",
    "ThreeTierMemoryStore",
    "open_sqlite_checkpointer",
]
