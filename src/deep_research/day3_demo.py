"""Day 3 实战演练：手写官方 MCP Server + MCP Client 动态接入 LangGraph 跑通！

运行方式（在项目根目录）：
    uv sync
    uv run python -m deep_research.day3_demo
"""

from __future__ import annotations

import asyncio
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from deep_research.config import get_chat_llm, settings
from deep_research.graph.state import ResearchState
from deep_research.mcp_client.bridge import MCPToolBridge


def build_mcp_langgraph(mcp_tools: list):
    """复用 Day 1 的 LangGraph 状态图骨架，把本地硬编码工具无缝替换为动态发现的 MCP 工具！"""
    llm_with_tools = get_chat_llm(temperature=0.1).bind_tools(mcp_tools)

    # 异步节点：使用 await ainvoke，与异步 MCP ToolNode 配合运行在同一个 asyncio 事件循环里
    async def agent_node(state: ResearchState) -> dict:
        system = SystemMessage(
            content=(
                "你是接入了 MCP 工具生态的研究助教。"
                "接到调研任务后，先调用 web_search 查证，再调用 save_research_note 把整理好的要点落盘保存，"
                "最后简明扼要地向用户汇报。"
            )
        )
        response = await llm_with_tools.ainvoke([system, *state["messages"]])
        return {"messages": [response]}

    tool_node = ToolNode(mcp_tools)

    def should_continue(state: ResearchState) -> Literal["tools", "__end__"]:
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "tools"
        return END

    builder = StateGraph(ResearchState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")

    return builder.compile(checkpointer=MemorySaver())


async def run_day3_demo() -> None:
    print("=" * 76)
    print(f"Day 3 实战：官方 FastMCP Server + MCP Client 动态接入 LangGraph | Chat={settings.model_name}")
    print("=" * 76)

    # 通过 async with 自动启动本地 Stdio MCP Server 子进程、握手，并在结束后优雅回收
    async with MCPToolBridge() as bridge:
        # ------------------------------------------------------------------
        # 实验 1：MCP 协议动态能力发现（Tools / Resources / Prompts 三大原语）
        # ------------------------------------------------------------------
        print("\n[实验 1] MCP 握手成功！动态发现服务端暴露的三大原语：")

        raw_tools = await bridge.list_tools_raw()
        print(f"  1) Tools（共 {len(raw_tools)} 个）：")
        for t in raw_tools:
            print(f"     - {t.name}: {(t.description or '').splitlines()[0]}")

        raw_resources = await bridge.list_resources_raw()
        print(f"  2) Resources（共 {len(raw_resources)} 个）：")
        for r in raw_resources:
            print(f"     - {r.uri} ({r.name})")

        raw_prompts = await bridge.list_prompts_raw()
        print(f"  3) Prompts（共 {len(raw_prompts)} 个）：")
        for p in raw_prompts:
            print(f"     - {p.name}: {(p.description or '').splitlines()[0]}")

        # 从服务端拉取标准调研提示词模板（演示 Prompts 原语）
        task_prompt = await bridge.get_prompt_text(
            "research_brief_prompt",
            arguments={"topic": "MCP 与 A2A 及 Agent Skills 的核心区别"},
        )
        print(f"\n[从 MCP Server 拉取的 Prompt 模板]\n{task_prompt}")

        # ------------------------------------------------------------------
        # 实验 2：把动态发现的 MCP 工具挂载进 LangGraph 状态图，端到端执行调研+落盘！
        # ------------------------------------------------------------------
        print("\n" + "=" * 76)
        print("[实验 2] LangGraph 挂载 MCP 工具执行端到端调研（检索 -> 整理 -> 保存文件）")
        print("=" * 76)

        mcp_tools = await bridge.load_langchain_tools()
        graph = build_mcp_langgraph(mcp_tools)

        config = {
            "configurable": {"thread_id": "day3-mcp-session-001"},
            "recursion_limit": 12,
        }

        result = await graph.ainvoke(
            {"messages": [HumanMessage(content=task_prompt)]},
            config=config,
        )

        # 打印本轮完整的工具调用轨迹，零黑盒透视 MCP 调用链路
        print("\n[Agent 调用 MCP 工具轨迹]")
        for msg in result["messages"]:
            tool_calls = getattr(msg, "tool_calls", None)
            if tool_calls:
                for tc in tool_calls:
                    print(f"  -> 请求调用 MCP Tool: {tc['name']}({tc['args']})")
            elif msg.type == "tool":
                preview = str(msg.content).replace("\n", " ")[:120]
                print(f"  <- MCP Server 返回 ({msg.name}): {preview}...")

        print("\n[Agent 最终汇报]")
        print(result["messages"][-1].content)

        # ------------------------------------------------------------------
        # 实验 3：调用 MCP Resource（notes://index）验证文件真的落盘了！
        # ------------------------------------------------------------------
        print("\n" + "=" * 76)
        print("[实验 3] 读取 MCP Resource (notes://index) 验收本地笔记落盘结果")
        print("=" * 76)
        notes_index = await bridge.read_resource("notes://index")
        print(notes_index)


if __name__ == "__main__":
    asyncio.run(run_day3_demo())
