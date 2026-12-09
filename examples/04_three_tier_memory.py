"""v2.0 三层持久化记忆引擎端到端演示与自检脚本。

验证内容：
1. L0 原始分级日志：user_id -> conversation_id -> session_id -> turn_index 自动分段，闲聊永不物理删除；
2. L1 SQLite Checkpointer：模拟服务重启后按 thread_id 无缝恢复 LangGraph 状态快照；
3. L2 冲突演进链：偏好变更时旧记忆不删除，软标记为 superseded 并记录 superseded_by 指针；
4. L2 软遗忘与抗遗忘再激活：30 天后 TTL 临时记忆软归档为 archived，高频命中记忆刷新访问时间与计数；
5. 多作用域隔离：user 私有隔离 + team 团队共享 + agent 全局共享。

运行方式：
    uv run python examples/04_three_tier_memory.py
    uv run python examples/04_three_tier_memory.py --live-llm   # 额外测试真实 LLM 异步记忆提炼
"""

from __future__ import annotations

import argparse
import asyncio
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from deep_research.memory import (
    MemoryConsolidator,
    ThreeTierMemoryStore,
    open_sqlite_checkpointer,
)


class _MiniState(TypedDict):
    note: str
    step: int


async def _verify_l1_sqlite_persistence(checkpoint_db: Path) -> None:
    """模拟服务进程重启，验证 L1 AsyncSqliteSaver 的跨重启状态恢复能力。"""
    def _node(state: _MiniState) -> dict:
        return {"note": state["note"] + " -> 已持久化到 SQLite", "step": state["step"] + 1}

    builder = StateGraph(_MiniState)
    builder.add_node("worker", _node)
    builder.add_edge(START, "worker")
    builder.add_edge("worker", END)

    thread_cfg = {"configurable": {"thread_id": "demo-restart-thread"}}

    # 第一次“进程运行”：写入状态并退出上下文（模拟服务关闭）
    async with open_sqlite_checkpointer(checkpoint_db) as saver1:
        graph1 = builder.compile(checkpointer=saver1)
        await graph1.ainvoke({"note": "用户研究课题：记忆引擎", "step": 1}, config=thread_cfg)

    # 第二次“进程重启”：重新连接同一个 SQLite 文件，读取旧 thread_id 状态
    async with open_sqlite_checkpointer(checkpoint_db) as saver2:
        graph2 = builder.compile(checkpointer=saver2)
        snapshot = await graph2.aget_state(thread_cfg)
        assert snapshot.values["step"] == 2
        assert "已持久化到 SQLite" in snapshot.values["note"]
        print(f"  [PASS] L1 跨重启恢复成功: thread_id=demo-restart-thread, state={snapshot.values}")


async def run_demo(live_llm: bool = False) -> None:
    print("=" * 76)
    print("DeepResearch v2.0 三层持久化记忆引擎（L0 + L1 + L2）自检演示")
    print("=" * 76)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        store = ThreeTierMemoryStore(
            db_path=tmp_path / "memory.db",
            use_embeddings=live_llm,
        )

        # ------------------------------------------------------------------
        # 1. L0 原始分级日志 + 自动 Session 分段（防 BigKey）
        # ------------------------------------------------------------------
        print("\n[1/5] 验证 L0 原始分级日志（永不删闲聊 + 自动 Session 分段防 BigKey）...")
        t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
        log1 = store.append_log(
            user_id="alice",
            conversation_id="conv-01",
            role="user",
            content="今天天气真不错，刚去操场跑了五公里！",
            max_turns_per_session=2,
            now=t0,
        )
        log2 = store.append_log(
            user_id="alice",
            conversation_id="conv-01",
            role="assistant",
            content="棒极了！运动完大脑更清醒，准备好继续学 Agent 架构了吗？",
            max_turns_per_session=2,
            now=t0 + timedelta(minutes=1),
        )
        log3 = store.append_log(
            user_id="alice",
            conversation_id="conv-01",
            role="user",
            content="我决定主攻 Python + FastAPI 大模型应用开发后端岗位，不再看纯前端岗位了。",
            max_turns_per_session=2,
            now=t0 + timedelta(minutes=2),
        )
        assert log1.session_id == "sess-001" and log1.turn_index == 1
        assert log2.session_id == "sess-001" and log2.turn_index == 2
        assert log3.session_id == "sess-002" and log3.turn_index == 1
        assert store.count_logs("alice") == 3
        print(
            f"  [PASS] 3 条原始日志（含闲聊）全部落盘，自动切分分段："
            f"log1={log1.session_id}#{log1.turn_index}, log3={log3.session_id}#{log3.turn_index}"
        )

        # ------------------------------------------------------------------
        # 2. L1 SQLite Checkpointer 跨重启恢复
        # ------------------------------------------------------------------
        print("\n[2/5] 验证 L1 SQLite Checkpointer（服务重启后按 thread_id 恢复）...")
        await _verify_l1_sqlite_persistence(tmp_path / "checkpoints.db")

        # ------------------------------------------------------------------
        # 3. L2 冲突覆盖演进链（superseded_by）+ 物理零丢失
        # ------------------------------------------------------------------
        print("\n[3/5] 验证 L2 冲突覆盖演进链（旧记忆不删，软标记 superseded）...")
        old_mem = store.add_memory(
            owner_id="alice",
            scope="user",
            memory_type="semantic",
            content="用户主攻前端全栈与 JS/CSS 工程方向",
            importance=0.85,
            source_log_id=log1.id,
            now=t0,
        )
        new_mem = store.update_memory(
            old_mem.id,
            new_content="用户主攻 Python + FastAPI 大模型 Agent 应用开发后端方向",
            importance=0.92,
            source_log_id=log3.id,
            now=t0 + timedelta(minutes=2),
        )
        temp_mem = store.add_memory(
            owner_id="alice",
            scope="user",
            memory_type="episodic",
            content="用户正在准备本周字节跳动面试，临时冲刺手撕链表题",
            importance=0.65,
            ttl_days=14,
            now=t0,
        )
        all_alice = store.list_memories(owner_id="alice", include_inactive=True)
        old_after = next(m for m in all_alice if m.id == old_mem.id)
        assert old_after.status == "superseded" and old_after.superseded_by == new_mem.id
        print(
            f"  [PASS] 演进链建立：Mem-{old_mem.id} (status={old_after.status}, "
            f"superseded_by={old_after.superseded_by}) -> Mem-{new_mem.id} (status={new_mem.status})"
        )

        # ------------------------------------------------------------------
        # 4. L2 30 天后的艾宾浩斯时间衰减 + TTL 软归档 + 命中再激活
        # ------------------------------------------------------------------
        print("\n[4/5] 验证 L2 时间衰减、TTL 软归档（archived）与命中再激活...")
        t_plus_30d = t0 + timedelta(days=30)
        recalled = store.recall(
            "帮我设计 Python FastAPI Agent 后端架构方案",
            user_id="alice",
            top_k=5,
            now=t_plus_30d,
        )
        recalled_ids = [r.record.id for r in recalled]
        assert new_mem.id in recalled_ids
        assert old_mem.id not in recalled_ids
        assert temp_mem.id not in recalled_ids

        all_after_30d = store.list_memories(owner_id="alice", include_inactive=True)
        temp_after = next(m for m in all_after_30d if m.id == temp_mem.id)
        new_after = next(m for m in all_after_30d if m.id == new_mem.id)
        assert temp_after.status == "archived"
        assert new_after.access_count == 1

        top = recalled[0]
        print(
            f"  [PASS] 30 天后临时记忆 Mem-{temp_mem.id} 已自动软归档 (status={temp_after.status})；"
            f"活跃记忆 Mem-{top.record.id} 命中召回："
            f"综合分={top.final_score:.3f} (语义={top.semantic_score:.3f}, "
            f"衰减后时效={top.recency_score:.3f}, 重要度={top.importance_score:.3f})，"
            f"再激活后 access_count={new_after.access_count}"
        )

        # ------------------------------------------------------------------
        # 5. 多作用域隔离（user 私有隔离 + team / agent 共享）
        # ------------------------------------------------------------------
        print("\n[5/5] 验证多作用域隔离（user 私有 vs team 共享 vs agent 全局）...")
        store.add_memory(
            owner_id="team_ai_infra",
            scope="team",
            content="团队所有 Python 后端服务统一使用 FastAPI + Pydantic v2 + uv 依赖管理",
            importance=0.90,
            now=t_plus_30d,
        )
        store.add_memory(
            owner_id="global",
            scope="agent",
            content="在深度研究报告中，涉及专有名词与错误码时优先使用混合检索而非纯向量检索",
            importance=0.80,
            now=t_plus_30d,
        )
        bob_hits = store.recall(
            "Python FastAPI 后端规范",
            user_id="bob",
            team_id="team_ai_infra",
            top_k=5,
            now=t_plus_30d,
        )
        bob_owners = {(h.record.scope, h.record.owner_id) for h in bob_hits}
        assert ("user", "alice") not in bob_owners
        assert ("team", "team_ai_infra") in bob_owners
        print(f"  [PASS] Bob 未泄露 Alice 私有记忆，成功召回团队/全局作用域: {bob_owners}")

        # 可选：真实 LLM 异步记忆整合测试
        if live_llm:
            print("\n[BONUS] 正在测试真实 LLM 异步提炼与冲突整合...")
            consolidator = MemoryConsolidator()
            res_chat = await consolidator.consolidate_async(
                store,
                user_id="alice",
                user_message="哈哈今天中午吃了碗牛肉面，撑死了",
                assistant_summary="吃饱了才有力气写代码呀！",
                source_log_id=log1.id,
            )
            print(f"  闲聊测试结果（期望 NOOP）: {res_chat}")

            res_pref = await consolidator.consolidate_async(
                store,
                user_id="alice",
                user_message="以后给我的架构分析报告都尽量多用 Markdown 对比表格，并附带具体代码示例。",
                assistant_summary="好的，后续报告都会优先采用对比表格与代码片段。",
                source_log_id=log3.id,
            )
            print(f"  偏好提炼测试结果（期望 ADD）: {res_pref}")

    print("\n🎉 所有三层记忆引擎核心能力自检全部通过！")


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepResearch v2.0 三层记忆引擎自检演示")
    parser.add_argument("--live-llm", action="store_true", help="同时调用真实 LLM 测试记忆提炼")
    args = parser.parse_args()
    asyncio.run(run_demo(live_llm=args.live_llm))


if __name__ == "__main__":
    main()
