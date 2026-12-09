"""L2 长期记忆异步提炼与冲突整合器（MemoryConsolidator）。

职责：
1. 在每轮对话结束后异步运行，不阻塞主链路响应；
2. 结合用户已有 active 记忆，由轻量 LLM 判断本轮信息应当：
   - ADD：提炼为新的长期记忆；
   - UPDATE：与某条旧记忆冲突/更新（如技术栈偏好变更），插入新记忆并将旧记忆软标记为 superseded；
   - ARCHIVE：旧记忆明确失效，软归档为 archived；
   - NOOP：纯闲聊或一次性寒暄（已在 L0 原始日志永久保留，不写入 L2 避免污染推理上下文）。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime
from typing import Any

from pydantic import ValidationError

from deep_research.config import chat_complete_text
from deep_research.memory.schemas import MemoryConsolidationOp, MemoryExtractionBatch, MemoryRecord
from deep_research.memory.store import ThreeTierMemoryStore

logger = logging.getLogger("deep_research.memory.extractor")


def _strip_json_fences(raw: str) -> str:
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL).strip()


class MemoryConsolidator:
    """负责从原始对话中异步提炼长期记忆并执行冲突整合（ADD / UPDATE / ARCHIVE / NOOP）。"""

    def __init__(self, *, temperature: float = 0.1) -> None:
        self.temperature = temperature

    def extract_operations_sync(
        self,
        *,
        user_message: str,
        assistant_summary: str,
        existing_memories: list[MemoryRecord],
    ) -> list[MemoryConsolidationOp]:
        """调用轻量 LLM 分析本轮对话是否包含值得沉淀或更新的长期记忆。"""
        existing_block = (
            "\n".join(
                f"- id={m.id} | scope={m.scope} | type={m.memory_type} | content={m.content}"
                for m in existing_memories
            )
            if existing_memories
            else "（当前暂无已存长期记忆）"
        )

        system_prompt = (
            "你是生产级 AI Agent 的长期记忆整合器（Memory Consolidator）。\n"
            "请对比【用户本轮发言】与【已有活跃长期记忆】，决定要执行的记忆操作：\n"
            "1. 如果本轮只是闲聊、寒暄、情绪吐槽或无长期复用价值的内容，必须输出 action='NOOP'（原始对话已由 L0 永久保存，不要污染 L2）；\n"
            "2. 如果包含用户长期画像、技术栈偏好、输出风格要求、项目背景或阶段性目标，输出 action='ADD'；\n"
            "3. 如果与某条已有记忆矛盾或发生更新（例如“之前学 Java，现在改投 Python Agent 岗”），必须输出 action='UPDATE' 并填写对应的 target_memory_id；\n"
            "4. 如果用户明确表示某条旧记忆已过期失效，输出 action='ARCHIVE' 并填写 target_memory_id；\n"
            "5. 每条记忆保持原子化、简明扼要（15~60 字），不要堆砌整段报告原文。\n"
            "严格输出合法 JSON（不要 Markdown 围栏）：\n"
            '{"operations": [{"action": "ADD|UPDATE|ARCHIVE|NOOP", "scope": "user", '
            '"memory_type": "semantic|episodic", "content": "...", "importance": 0.8, '
            '"target_memory_id": null, "ttl_days": null, "reason": "..."}]}'
        )
        user_prompt = (
            f"【已有活跃长期记忆】\n{existing_block}\n\n"
            f"【用户本轮发言】\n{user_message[:1200]}\n\n"
            f"【助手回复摘要】\n{assistant_summary[:800]}"
        )

        raw = chat_complete_text(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            reasoning_effort="low",
        )
        cleaned = _strip_json_fences(raw)
        batch = MemoryExtractionBatch.model_validate(json.loads(cleaned))
        return batch.operations

    def consolidate_sync(
        self,
        store: ThreeTierMemoryStore,
        *,
        user_id: str,
        user_message: str,
        assistant_summary: str,
        source_log_id: int | None = None,
        team_id: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """同步执行一次“提炼 -> 落库/演进”整合闭环，返回执行摘要。"""
        existing = store.list_memories(owner_id=user_id, scope="user", include_inactive=False)
        try:
            ops = self.extract_operations_sync(
                user_message=user_message,
                assistant_summary=assistant_summary,
                existing_memories=existing,
            )
        except (json.JSONDecodeError, ValidationError, Exception) as exc:
            logger.warning("L2 长期记忆提炼 JSON 解析或调用失败（不影响主流程）: %s", exc)
            return {"added": [], "updated": [], "archived": [], "noop": 0, "error": str(exc)}

        existing_ids = {m.id for m in existing}
        summary: dict[str, Any] = {"added": [], "updated": [], "archived": [], "noop": 0}

        for op in ops:
            if op.action == "NOOP":
                summary["noop"] += 1
                continue

            owner = user_id
            if op.scope == "team" and team_id:
                owner = team_id
            elif op.scope == "agent":
                owner = "global"

            if op.action == "ADD" and op.content.strip():
                rec = store.add_memory(
                    owner_id=owner,
                    content=op.content,
                    scope=op.scope,
                    memory_type=op.memory_type,
                    importance=op.importance,
                    source_log_id=source_log_id,
                    ttl_days=op.ttl_days,
                    now=now,
                )
                summary["added"].append(rec.model_dump())

            elif op.action == "UPDATE" and op.content.strip():
                if op.target_memory_id in existing_ids:
                    rec = store.update_memory(
                        op.target_memory_id,
                        new_content=op.content,
                        importance=op.importance,
                        source_log_id=source_log_id,
                        ttl_days=op.ttl_days,
                        now=now,
                    )
                    summary["updated"].append(
                        {"old_id": op.target_memory_id, "new_record": rec.model_dump()}
                    )
                else:
                    # 若 LLM 给的旧 ID 不存在，降级为 ADD 避免丢信息
                    rec = store.add_memory(
                        owner_id=owner,
                        content=op.content,
                        scope=op.scope,
                        memory_type=op.memory_type,
                        importance=op.importance,
                        source_log_id=source_log_id,
                        ttl_days=op.ttl_days,
                        now=now,
                    )
                    summary["added"].append(rec.model_dump())

            elif op.action == "ARCHIVE" and op.target_memory_id in existing_ids:
                if store.archive_memory(op.target_memory_id):
                    summary["archived"].append(op.target_memory_id)

        return summary

    async def consolidate_async(
        self,
        store: ThreeTierMemoryStore,
        *,
        user_id: str,
        user_message: str,
        assistant_summary: str,
        source_log_id: int | None = None,
        team_id: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """异步封装：放进独立线程执行，不阻塞 FastAPI/LangGraph 事件循环。"""
        return await asyncio.to_thread(
            self.consolidate_sync,
            store,
            user_id=user_id,
            user_message=user_message,
            assistant_summary=assistant_summary,
            source_log_id=source_log_id,
            team_id=team_id,
            now=now,
        )
