"""v3.0 同窗口多轮连续追问 + L0 指代消解 + 跳过检索短路编辑 + 多窗口隔离端到端验证。

演示完整真实多轮交互链路（彻底告别“一次性问答机器”）：
- 窗口 A 第 1 轮：明确询问 GSSC-2025 上下文网关（进入 simple_rag，写入 L0）
- 窗口 A 第 2 轮：代词追问「它为什么会报 ERR-4092，三步处置法是什么？」
  -> 从 L0 拉取窗口 A 最近历史 -> 指代消解把“它”还原为 GSSC-2025 -> 精准命中 [Doc-04]！
- 窗口 A 第 3 轮：编辑类追问「把上面排查方案精简成 3 条适合发值班群的极简清单」
  -> Router 识别为 followup_edit -> 跳过 Researcher/NoteKeeper，零检索开销 3 秒直达 Writer 改写！
- 窗口 B（新 conversation_id）：验证 `list_conversations` 聚合多窗口，且窗口 B 不混入窗口 A 短期历史。

运行方式：
    uv run python examples/07_multiturn_memory_and_followup.py
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from deep_research.graph.deep_research_graph import (
    create_default_retriever,
    run_deep_research,
)
from deep_research.memory import ThreeTierMemoryStore


async def main() -> None:
    print("=" * 78)
    print("DeepResearch v3.0 多窗口记忆闭环 + 指代消解 + 跳过检索短路编辑 端到端实测")
    print("=" * 78)

    retriever = await asyncio.to_thread(create_default_retriever)

    with tempfile.TemporaryDirectory() as tmp_dir:
        store = ThreeTierMemoryStore(db_path=Path(tmp_dir) / "v3_memory.db", use_embeddings=False)
        uid = "ustc_lirui"
        conv_a = "conv-gssc-debug"
        conv_b = "conv-new-window"

        # ------------------------------------------------------------------
        # 窗口 A · Turn 1：建立上下文主题（GSSC-2025 网关）
        # ------------------------------------------------------------------
        print("\n[Turn 1 | 窗口 A] 用户：介绍一下内部代号 GSSC-2025 是做什么的系统？")
        r1 = await run_deep_research(
            "介绍一下内部代号 GSSC-2025 是做什么的系统？",
            thread_id=conv_a,
            user_id=uid,
            retriever=retriever,
            memory_store=store,
            enable_memory=True,
            use_sqlite_checkpointer=False,
        )
        print(
            f"  -> 路由=`{r1.get('route_decision')}` | 耗时={r1['metrics']['elapsed_sec']}s\n"
            f"  -> 回复摘要：{r1['draft_report'][:160].replace(chr(10), ' ')}..."
        )

        # ------------------------------------------------------------------
        # 窗口 A · Turn 2：代词追问 -> L0 滑动窗口指代消解！
        # ------------------------------------------------------------------
        print("\n[Turn 2 | 窗口 A] 用户：它频繁报 ERR-4092 的根因和三步处置法是什么？")
        r2 = await run_deep_research(
            "它频繁报 ERR-4092 的根因和三步处置法是什么？",
            thread_id=conv_a,
            user_id=uid,
            retriever=retriever,
            memory_store=store,
            enable_memory=True,
            use_sqlite_checkpointer=False,
        )
        print(
            f"  -> 指代消解=`{r2['metrics'].get('coreference_resolved')}` | 消解后问题=`{r2.get('topic')}`\n"
            f"  -> 路由=`{r2.get('route_decision')}` | 耗时={r2['metrics']['elapsed_sec']}s\n"
            f"  -> 回复摘要：{r2['draft_report'][:200].replace(chr(10), ' ')}..."
        )
        assert "GSSC-2025" in r2.get("topic", "") or "4092" in r2.get("draft_report", "")
        assert "1200" in r2.get("draft_report", "") or "Doc-04" in r2.get("draft_report", "")

        # ------------------------------------------------------------------
        # 窗口 A · Turn 3：追问改写 -> followup_edit 短路跳过 RAG！
        # ------------------------------------------------------------------
        print("\n[Turn 3 | 窗口 A] 用户：把上面这份排查方案精简成 3 条适合发值班群的极简清单（不要重新查资料）")
        r3 = await run_deep_research(
            "把上面这份排查方案精简成 3 条适合发值班群的极简清单",
            thread_id=conv_a,
            user_id=uid,
            retriever=retriever,
            memory_store=store,
            enable_memory=True,
            use_sqlite_checkpointer=False,
        )
        print(
            f"  -> 路由=`{r3.get('route_decision')}` | skipped_rag=`{r3['metrics'].get('skipped_rag')}` | "
            f"耗时={r3['metrics']['elapsed_sec']}s\n"
            f"  -> 精简清单：\n{r3['draft_report']}"
        )
        assert r3.get("route_decision") == "direct_context"
        assert r3["metrics"].get("skipped_rag") is True

        # ------------------------------------------------------------------
        # 窗口 B · 多窗口列表与隔离验证
        # ------------------------------------------------------------------
        print("\n[窗口 B] 新开独立会话验证多窗口聚合与 L0 上下文隔离...")
        await run_deep_research(
            "你好，开启一个新的研究窗口，今天先打个招呼",
            thread_id=conv_b,
            user_id=uid,
            retriever=retriever,
            memory_store=store,
            enable_memory=True,
            use_sqlite_checkpointer=False,
        )
        convs = store.list_conversations(uid)
        conv_ids = {c.conversation_id for c in convs}
        assert conv_a in conv_ids and conv_b in conv_ids
        assert len(store.get_conversation_window(uid, conv_a, limit=20)) == 6
        assert len(store.get_conversation_window(uid, conv_b, limit=20)) == 2
        for c in convs:
            print(
                f"  - 窗口 `{c.conversation_id}` | 标题={c.title} | 消息数={c.message_count} | 分段数={c.session_count}"
            )

    print("\n🎉 v3.0 多轮连续追问、L0 指代消解、跳过检索短路编辑与多窗口隔离全部通过！")


if __name__ == "__main__":
    asyncio.run(main())
