"""GSSC 上下文工程包：导出核心 ContextManager 与兼容组件。"""

from deep_research.context.compressor import (
    ContextCompressor,
    ResearchNote,
    count_tokens,
    truncate_to_tokens,
)
from deep_research.context.manager import (
    ContextBudgetReport,
    ContextManager,
    GatheredContext,
    SelectedContext,
    StructuredContext,
)

__all__ = [
    "ContextBudgetReport",
    "ContextCompressor",
    "ContextManager",
    "GatheredContext",
    "ResearchNote",
    "SelectedContext",
    "StructuredContext",
    "count_tokens",
    "truncate_to_tokens",
]
