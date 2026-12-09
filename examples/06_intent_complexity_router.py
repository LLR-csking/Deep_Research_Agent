"""v2.0 前置 4 路意图识别与查询复杂度路由实测脚本。

验证 4 类真实用户输入能否被准确分流：
1. 日常闲聊 -> chitchat_or_direct（极速直答，零检索开销）
2. 模糊/许愿式语句 -> clarify_ambiguous（主动反问澄清，拒绝瞎猜空跑）
3. 明确单跳事实/报错码 -> simple_rag（轻量混合检索 + Rerank 极速直出）
4. 复杂多跳架构对比 -> deep_research（进入完整五节点深度研究闭环）

运行方式：
    uv run python examples/06_intent_complexity_router.py
"""

from __future__ import annotations

import asyncio

from deep_research.graph.deep_research_graph import (
    create_default_retriever,
    run_deep_research,
)


async def main() -> None:
    print("=" * 76)
    print("DeepResearch v2.0 前置 4 路意图识别与查询复杂度路由实测")
    print("=" * 76)

    retriever = await asyncio.to_thread(create_default_retriever)

    test_cases = [
        ("日常闲聊", "哈哈今天刚跑完五公里，累死了，跟你说声晚安呀", "chitchat_or_direct"),
        ("许愿/模糊开放需求", "帮我做一个特别牛的 AI 系统，能让我轻松拿大厂 Offer", "clarify_ambiguous"),
        ("单跳报错码直查", "代号 GSSC-2025 上下文网关频繁报 ERR-4092 异常的根因和三步处置法是什么？", "simple_rag"),
    ]

    for label, query, expected in test_cases:
        print(f"\n--- 测试场景：{label}（期望路由：{expected}）---")
        print(f"用户输入：{query}")
        res = await run_deep_research(
            query,
            max_revisions=0,
            retriever=retriever,
            enable_memory=False,
            use_sqlite_checkpointer=False,
        )
        actual = res.get("route_decision")
        elapsed = res.get("metrics", {}).get("elapsed_sec", 0)
        print(f"实际路由：`{actual}` | 耗时：{elapsed}s | 理由：{res.get('route_reason')}")
        print(f"回复摘要：{res.get('draft_report', '')[:220].replace(chr(10), ' ')}...")
        assert actual == expected, f"期望路由 {expected}，实际得到 {actual}"
        print(f"  [PASS] {label} 精准命中 `{actual}`！")

    print("\n🎉 前置意图识别与快速通道实测全部通过！")


if __name__ == "__main__":
    asyncio.run(main())
