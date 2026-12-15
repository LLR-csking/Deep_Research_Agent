"""示例 01：原生 OpenAI Function Calling 容错机制 + LangGraph 最小状态图闭环。

演示内容：
1. 基于 ToolRegistry 的 Pydantic 自动 JSON Schema 导出、三层异常自愈与步数熔断；
2. LangGraph StateGraph + Conditional Edge + MemorySaver 会话级状态持久化。

运行方式：
    uv run python examples/01_tool_calling_and_stategraph.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field, ValidationError

from deep_research.config import get_chat_llm, get_openai_client, settings
from deep_research.graph.state import ResearchState


@dataclass
class _ToolSpec:
    name: str
    description: str
    args_schema: type[BaseModel]
    func: Callable[..., Any]

    def to_openai_tool(self) -> dict[str, Any]:
        schema = self.args_schema.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


class ToolRegistry:
    """示例内自包含的原生 Function Calling 注册器与三层异常自愈执行器。"""

    def __init__(self) -> None:
        self._tools: dict[str, _ToolSpec] = {}

    def register(
        self,
        *,
        name: str,
        description: str,
        args_schema: type[BaseModel],
        func: Callable[..., Any],
    ) -> None:
        self._tools[name] = _ToolSpec(
            name=name,
            description=description,
            args_schema=args_schema,
            func=func,
        )

    def get_openai_tools(self) -> list[dict[str, Any]]:
        return [spec.to_openai_tool() for spec in self._tools.values()]

    def execute_safely(self, tool_name: str, raw_arguments: str) -> str:
        spec = self._tools.get(tool_name)
        if spec is None:
            return f"[ToolError] 未知工具 '{tool_name}'。"
        try:
            parsed_args = json.loads(raw_arguments) if raw_arguments else {}
        except json.JSONDecodeError as e:
            return f"[ToolError] 参数 JSON 解析失败：{e}。请严格输出合法 JSON 对象并重试。"
        try:
            validated = spec.args_schema.model_validate(parsed_args)
        except ValidationError as e:
            return f"[ToolError] 参数校验失败：{e}。请根据工具参数定义修正后重试。"
        try:
            result = spec.func(**validated.model_dump())
            return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        except Exception as e:
            return f"[ToolError] 工具 '{tool_name}' 执行异常（{type(e).__name__}: {e}）。"


class QueryDocArgs(BaseModel):
    keyword: str = Field(..., min_length=2, description="要检索的关键词（至少 2 个字符）")
    top_k: int = Field(default=3, ge=1, le=5, description="返回条数，必须在 1~5 之间")


def mock_knowledge_search(keyword: str, top_k: int = 3) -> str:
    """模拟本地知识库检索。"""
    docs = [
        "LangGraph 使用有向状态图（StateGraph）管理 Agent 流程，支持条件路由与 Checkpointer 持久化。",
        "MCP（Model Context Protocol）统一了 Agent 与外部工具/数据源的接入标准，支持 Stdio 和 SSE 传输。",
        "上下文工程通过 GSSC（Gather/Select/Structure/Compress）管理有限 Token 预算，防止长程任务失忆。",
        "BM25 + 向量混合检索结合 RRF 倒数排名融合，可同时提升专有名词精确匹配与语义召回率。",
    ]
    hits = [d for d in docs if keyword.lower() in d.lower()]
    if not hits:
        return f"未找到包含 '{keyword}' 的文档，建议换用更通用的英文缩写（如 LangGraph、MCP、BM25）重试。"
    return "\n".join(f"- {h}" for h in hits[:top_k])


def run_native_function_calling_demo() -> None:
    print("\n" + "=" * 70)
    print("示例 1A：原生 Function Calling + ToolRegistry 容错自愈 + max_steps 熔断")
    print("=" * 70)

    registry = ToolRegistry()
    registry.register(
        name="search_notes",
        description="在知识库中按关键词检索相关技术文档",
        args_schema=QueryDocArgs,
        func=mock_knowledge_search,
    )

    client = get_openai_client()
    messages: list[dict] = [
        {
            "role": "system",
            "content": (
                "你是严谨的技术研究助手。回答问题前必须优先调用 search_notes 工具查证；"
                "如果工具返回错误或未找到结果，请根据提示调整参数重试。"
            ),
        },
        {
            "role": "user",
            "content": "请先用 top_k=10 查一下笔记里关于 MCP 的内容（注意：如果参数不合法请自动修正），然后一句话总结。",
        },
    ]

    max_steps = 5
    for step in range(1, max_steps + 1):
        print(f"\n--- [Step {step}/{max_steps}] 调用 LLM ---")
        resp = client.chat.completions.create(
            model=settings.model_name,
            messages=messages,
            tools=registry.get_openai_tools(),
            tool_choice="auto",
            temperature=0.1,
        )
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))

        if not msg.tool_calls:
            print(f"[Final Answer]\n{msg.content}")
            return

        for tc in msg.tool_calls:
            print(f"  -> LLM 请求调用工具: {tc.function.name}({tc.function.arguments})")
            observation = registry.execute_safely(tc.function.name, tc.function.arguments)
            print(f"  <- 工具返回 Observation: {observation}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": observation,
                }
            )

    print(f"\n[Circuit Breaker] 达到最大步数 {max_steps}，触发熔断防止死循环。")


@tool
def search_agent_notes(keyword: str) -> str:
    """检索技术知识库，支持关键词如 LangGraph、MCP、BM25、上下文。"""
    return mock_knowledge_search(keyword=keyword, top_k=3)


@tool
def save_temp_note(title: str, content: str) -> str:
    """保存一条临时研究笔记。当用户要求记录或整理要点时调用，需传入标题 title 和正文 content。"""
    print(f"[Saved Note] {title}: {content}")
    return f"已成功保存笔记：{title}"


def build_minimal_langgraph():
    """构建最小可运行 LangGraph：agent_node <-> tool_node（带条件路由与 Checkpointer）。"""
    tools = [search_agent_notes, save_temp_note]
    llm_with_tools = get_chat_llm(temperature=0.1).bind_tools(tools)

    def agent_node(state: ResearchState) -> dict:
        system = SystemMessage(
            content="你是 AI 工程助教，优先调用 search_agent_notes 检索后再简明回答。"
        )
        response = llm_with_tools.invoke([system, *state["messages"]])
        return {"messages": [response]}

    tool_node = ToolNode(tools)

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


def run_minimal_langgraph_demo() -> None:
    print("\n" + "=" * 70)
    print("示例 1B：LangGraph 最小状态图闭环 + MemorySaver 多轮记忆")
    print("=" * 70)

    graph = build_minimal_langgraph()
    print("\n[Mermaid 状态图结构]")
    print(graph.get_graph().draw_mermaid())

    config = {"configurable": {"thread_id": "example-session-001"}, "recursion_limit": 10}

    print("\n--- 第 1 轮对话 ---")
    res1 = graph.invoke(
        {"messages": [HumanMessage(content="查一下笔记里 LangGraph 的核心特点是什么？")]},
        config=config,
    )
    print(f"[Assistant]: {res1['messages'][-1].content}")

    print("\n--- 第 2 轮对话（验证 Checkpointer 多轮状态恢复）---")
    res2 = graph.invoke(
        {"messages": [HumanMessage(content="基于你刚才查到的内容，把它精简成 15 个字以内。")]},
        config=config,
    )
    print(f"[Assistant]: {res2['messages'][-1].content}")


if __name__ == "__main__":
    run_native_function_calling_demo()
    run_minimal_langgraph_demo()
