"""三层持久化记忆引擎的数据契约与 Pydantic 模型。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

MemoryScope = Literal["user", "team", "agent"]
MemoryType = Literal["semantic", "episodic"]
MemoryStatus = Literal["active", "superseded", "archived"]
ConsolidationAction = Literal["ADD", "UPDATE", "ARCHIVE", "NOOP"]


class ConversationLogEntry(BaseModel):
    """L0 原始分级对话日志单条记录（永不物理删除，按层级拆细防 BigKey）。"""

    id: int
    user_id: str
    conversation_id: str
    session_id: str
    turn_index: int
    role: Literal["user", "assistant", "system"]
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class ConversationSummary(BaseModel):
    """L0 多对话窗口概览（按 user_id 聚合各个 conversation_id 的摘要与分段统计）。"""

    conversation_id: str
    user_id: str
    title: str
    message_count: int
    session_count: int
    last_active_at: str


class MemoryRecord(BaseModel):
    """L2 长期记忆记录（支持多作用域隔离、版本演进链与软遗忘状态流转）。"""

    id: int
    scope: MemoryScope = "user"
    owner_id: str
    memory_type: MemoryType = "semantic"
    content: str
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    status: MemoryStatus = "active"
    superseded_by: int | None = None
    source_log_id: int | None = None
    created_at: str
    last_accessed_at: str
    access_count: int = 0
    ttl_days: int | None = None


class RecalledMemory(BaseModel):
    """L2 混合打分召回结果（透明展示三维得分明细，方便调试与面试讲解）。"""

    record: MemoryRecord
    semantic_score: float = Field(..., ge=0.0, le=1.0)
    recency_score: float = Field(..., ge=0.0, le=1.0)
    importance_score: float = Field(..., ge=0.0, le=1.0)
    final_score: float = Field(..., ge=0.0, le=1.0)


class MemoryConsolidationOp(BaseModel):
    """LLM 对单条候选长期记忆给出的整合决策（ADD / UPDATE / ARCHIVE / NOOP）。"""

    action: ConsolidationAction = Field(
        ...,
        description="ADD=新增长期记忆；UPDATE=更新覆盖旧记忆（旧条目标记 superseded）；ARCHIVE=归档失效记忆；NOOP=无长期价值（如纯闲聊，仅留存在 L0 日志）",
    )
    scope: MemoryScope = Field(
        default="user",
        description="记忆作用域：user（个人画像/偏好）、team（团队规范）、agent（系统级通用经验）",
    )
    memory_type: MemoryType = Field(
        default="semantic",
        description="semantic=事实/偏好/长期约束；episodic=具体事件/阶段性研究经历",
    )
    content: str = Field(
        default="",
        description="精炼后的单条原子记忆陈述（例如：'用户偏好 Python + FastAPI 后端技术栈，报告需附带架构对比表'）",
    )
    importance: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="重要度 0.0~1.0（核心职业/技术栈偏好 0.8~0.95，一般兴趣 0.5~0.7，短期临时需求 0.3~0.5）",
    )
    target_memory_id: int | None = Field(
        default=None,
        description="当 action 为 UPDATE 或 ARCHIVE 时，填写被替代/归档的旧记忆 ID",
    )
    ttl_days: int | None = Field(
        default=None,
        ge=1,
        le=3650,
        description="可选过期天数（例如临时面试冲刺目标可设为 14 天；长期稳定画像留空 None）",
    )
    reason: str = Field(default="", description="做出该整合决策的简明原因")

    @field_validator("content", "reason", mode="before")
    @classmethod
    def _coerce_none_str(cls, v: Any) -> str:
        return "" if v is None else str(v)

    @field_validator("scope", mode="before")
    @classmethod
    def _coerce_none_scope(cls, v: Any) -> str:
        return "user" if v is None else v

    @field_validator("memory_type", mode="before")
    @classmethod
    def _coerce_none_type(cls, v: Any) -> str:
        return "semantic" if v is None else v

    @field_validator("importance", mode="before")
    @classmethod
    def _coerce_none_importance(cls, v: Any) -> float:
        return 0.6 if v is None else float(v)


class MemoryExtractionBatch(BaseModel):
    """单轮对话后 LLM 异步提炼的记忆整合操作列表。"""

    operations: list[MemoryConsolidationOp] = Field(default_factory=list)
