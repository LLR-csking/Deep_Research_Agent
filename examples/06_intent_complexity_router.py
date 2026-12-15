"""v3.1 前置 3 路垂直路由 + 横切 GSSC ContextManager 4 槽位压缩自检脚本。

验证内容：
1. 横切 GSSC ContextManager：验证多轮超长历史下「早期滚动摘要 + 近期原文滑动窗口 + XML 沙箱与尾部硬约束绝不被破坏」；
2. 3 路垂直路由实测：
   - 模糊许愿/非研究边界 -> direct_context（直接复用 Writer 简洁引导，跳过检索与 Reflector）
   - 明确单跳报错码 -> simple_rag（走 FastRAG 极速直出）

运行方式：
    uv run python examples/06_intent_complexity_router.py
"""

from __future__ import annotations

import asyncio

from deep_research.context import ContextManager, ResearchNote
from deep_research.graph.deep_research_graph import (
    create_default_retriever,
    run_deep_research,
)
from deep_research.memory import ConversationLogEntry


def _verify_cross_cutting_gssc_manager() -> None:
    print("\n--- [单元测试] 验证横切 GSSC ContextManager（4 槽位预算驱动定向压缩）---")
    mgr = ContextManager()
    # 模拟同一窗口已有 6 条历史消息（3 轮对话）+ 3 条研究笔记，在紧张预算下触发定向压缩
    fake_history = [
        ConversationLogEntry(
            id=i,
            user_id="alice",
            conversation_id="conv-1",
            session_id="sess-001",
            turn_index=i,
            role="user" if i % 2 == 1 else "assistant",
            content=f"第 {i} 条历史消息：讨论 GSSC-2025 上下文网关与混合检索细节，包含较长工程背景描述。" * 5,
            created_at="2026-12-15T10:00:00+00:00",
        )
        for i in range(1, 7)
    ]
    fake_notes = [
        ResearchNote(
            sub_question=f"子问题 {k}",
            summary=f"关于架构维度 {k} 的核心结论。",
            key_facts=[f"关键证据 {k}：量化指标显著优化 [Doc-0{k}]"],
            citations=[f"Doc-0{k}"],
            raw_tokens=500,
            compressed_tokens=80,
        )
        for k in range(1, 4)
    ]

    prompt, report = mgr.build_context(
        mode="research",
        user_query="总结多轮讨论并给出架构对比",
        l0_history=fake_history,
        notes=fake_notes,
        latest_critique="请务必保留 [Doc-01] 与 [Doc-03] 引用",
        token_budget=620,
    )
    print(
        f"  [PASS] 预算={report.budget_tokens} tok | 压缩前={report.before_tokens} -> 压缩后={report.final_tokens} tok | "
        f"触发早期历史摘要={report.compressed_older_history} | 裁剪中间笔记={report.dropped_middle_notes}"
    )
    assert report.was_compressed
    assert report.compressed_older_history
    # 硬性安全与 U 型结构断言：尾部反思约束与 XML 闭合标签绝不可被截断！
    assert "# 最新反思与补充要求" in prompt
    assert "</recent_conversation>" in prompt
    assert "</older_conversation_summary>" in prompt


async def main() -> None:
    print("=" * 76)
    print("DeepResearch v3.1 极简 3 路垂直路由 + 横切 GSSC ContextManager 实测")
    print("=" * 76)

    _verify_cross_cutting_gssc_manager()

    retriever = await asyncio.to_thread(create_default_retriever)
    test_cases = [
        ("模糊/非研究边界引导", "帮我做一个特别牛的系统，能让我轻松拿 Offer", "direct_context"),
        ("单跳报错码直查", "代号 GSSC-2025 上下文网关频繁报 ERR-4092 异常的根因和三步处置法是什么？", "simple_rag"),
    ]

    for label, query, expected in test_cases:
        print(f"\n--- 测试场景：{label}（期望路由：{expected}）---")
        res = await run_deep_research(
            query,
            max_revisions=0,
            retriever=retriever,
            enable_memory=False,
            use_sqlite_checkpointer=False,
        )
        actual = res.get("route_decision")
        elapsed = res.get("metrics", {}).get("elapsed_sec", 0)
        print(f"实际路由=`{actual}` | 耗时={elapsed}s | 理由={res.get('route_reason')}")
        print(f"回复摘要：{res.get('draft_report', '')[:200].replace(chr(10), ' ')}...")
        assert actual == expected, f"期望路由 {expected}，实际得到 {actual}"
        print(f"  [PASS] {label} 精准命中 `{actual}`！")

    print("\n🎉 极简 3 路垂直路由与横切 GSSC ContextManager 实测全部通过！")


if __name__ == "__main__":
    asyncio.run(main())
