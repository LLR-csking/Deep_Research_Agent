"""示例 03：官方 MCP SDK v2 服务端能力发现与 LangGraph 动态桥接。

演示内容：
1. 动态发现 MCP Server 暴露的 Tools / Resources / Prompts 三大原语；
2. 通过 MCPToolBridge 将远端工具动态挂载至 LangGraph 执行端到端调研与笔记落盘；
3. 读取只读资源 notes://index 验证持久化结果。

运行方式：
    uv run python examples/03_mcp_langgraph_bridge.py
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
    """构建动态挂载 MCP 工具的异步 LangGraph 状态图。"""
    llm_with_tools = get_chat_llm(temperature=0.1).bind_tools(mcp_tools)

    async def agent_node(state: ResearchState) -> dict:
        system = SystemMessage(
            content=(
                "你是接入了 MCP 工具生态的研究助手。"
                "接到调研任务后，先调用 web_search 查证，再调用 save_research_note 把要点落盘保存，"
                "最后简明向用户汇报。"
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


async def run_mcp_bridge_demo() -> None:
    print("=" * 76)
    print(f"MCP SDK v2 能力发现与 LangGraph 动态桥接示例 | Chat={settings.model_name}")
    print("=" * 76)

    async with MCPToolBridge() as bridge:
        raw_tools = await bridge.list_tools_raw()
        raw_resources = await bridge.list_resources_raw()
        raw_prompts = await bridge.list_prompts_raw()

        print(f"\n[1] 动态发现三大原语：Tools={len(raw_tools)}, Resources={len(raw_resources)}, Prompts={len(raw_prompts)}")
        for t in raw_tools:
            print(f"    - Tool: {t.name}")
        for r in raw_resources:
            print(f"    - Resource: {r.uri}")
        for p in raw_prompts:
            print(f"    - Prompt: {p.name}")

        task_prompt = await bridge.get_prompt_text(
            "research_brief_prompt",
            arguments={"topic": "MCP 与 A2A 及 Agent Skills 的核心区别"},
        )

        mcp_tools = await bridge.load_langchain_tools()
        graph = build_mcp_langgraph(mcp_tools)

        config = {
            "configurable": {"thread_id": "mcp-bridge-session-001"},
            "recursion_limit": 12,
        }
        result = await graph.ainvoke({"messages": [HumanMessage(content=task_prompt)]}, config=config)

        print("\n[2] Agent 最终汇报：")
        print(result["messages"][-1].content)

        print("\n[3] 读取 MCP Resource (notes://index) 验收落盘结果：")
        print(await bridge.read_resource("notes://index"))


if __name__ == "__main__":
    asyncio.run(run_mcp_bridge_demo())
