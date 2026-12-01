"""Day 3 核心模块 B：零黑盒 MCP Client 与 LangGraph 动态工具桥接器。

核心原理（告别黑盒适配器，直接看透 MCP 协议交互全流程）：
1. 通过 stdio_client 启动 MCP Server 子进程（像插上一根 Type-C 数据线）；
2. 通过 ClientSession.initialize() 完成 MCP 协议握手；
3. 运行时动态发现（Discovery）服务端暴露的 Tools / Resources / Prompts，Agent 端无需硬编码工具逻辑；
4. 将每个 MCP Tool 的 JSON Schema 动态转成 LangChain StructuredTool，直接喂给 Day 1 的 LangGraph！
"""

from __future__ import annotations

import os
import sys
from contextlib import AsyncExitStack
from typing import Any

from langchain_core.tools import StructuredTool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field, create_model

_JSON_TYPE_MAP: dict[str, type[Any]] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def _json_schema_to_pydantic(tool_name: str, input_schema: dict[str, Any]) -> type[BaseModel]:
    """将 MCP Server 下发的 JSON Schema 动态编译为 Pydantic 参数校验模型。"""
    properties: dict[str, Any] = input_schema.get("properties", {}) or {}
    required: set[str] = set(input_schema.get("required", []) or [])

    fields: dict[str, tuple[Any, Any]] = {}
    for field_name, prop in properties.items():
        py_type = _JSON_TYPE_MAP.get(prop.get("type", "string"), Any)
        desc = prop.get("description", "")
        if field_name in required:
            fields[field_name] = (py_type, Field(..., description=desc))
        else:
            default_val = prop.get("default", None)
            fields[field_name] = (py_type | None, Field(default=default_val, description=desc))

    safe_model_name = f"MCP_{tool_name}_Args"
    return create_model(safe_model_name, **fields)


class MCPToolBridge:
    """管理本地 Stdio MCP Server 生命周期，并将其能力动态桥接到 LangGraph。"""

    def __init__(
        self,
        server_module: str = "deep_research.mcp_server.research_server",
        python_executable: str | None = None,
    ) -> None:
        self._server_module = server_module
        self._python_executable = python_executable or sys.executable
        self._exit_stack: AsyncExitStack | None = None
        self.session: ClientSession | None = None

    async def __aenter__(self) -> MCPToolBridge:
        """进入 async with 块：启动 MCP Server 子进程并完成协议握手。"""
        self._exit_stack = AsyncExitStack()

        # Windows 关键保护：强制子进程使用 UTF-8 编码，防止中文通过 Stdio 管道乱码
        env = {
            **os.environ,
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        server_params = StdioServerParameters(
            command=self._python_executable,
            args=["-m", self._server_module],
            env=env,
        )

        try:
            # 1. 启动子进程并拿到异步读写管道 (read_stream, write_stream)
            read_stream, write_stream = await self._exit_stack.enter_async_context(
                stdio_client(server_params)
            )
            # 2. 在管道上建立 JSON-RPC MCP 会话
            self.session = await self._exit_stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            # 3. 发送 initialize 握手请求，交换协议版本与能力声明
            await self.session.initialize()
            return self
        except BaseException:
            # 如果握手失败，立刻在当前同一协程任务里清理子进程，避免 anyio cancel scope 报错
            await self._exit_stack.aclose()
            self.session = None
            self._exit_stack = None
            raise

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """退出 async with 块：优雅关闭会话并回收子进程。"""
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
        self.session = None
        self._exit_stack = None

    def _require_session(self) -> ClientSession:
        if self.session is None:
            raise RuntimeError("MCP 会话未连接！请在 `async with MCPToolBridge() as bridge:` 中使用。")
        return self.session

    async def list_tools_raw(self):
        """动态发现服务端暴露的所有 Tools。"""
        resp = await self._require_session().list_tools()
        return resp.tools

    async def list_resources_raw(self):
        """动态发现服务端暴露的所有只读 Resources。"""
        resp = await self._require_session().list_resources()
        return resp.resources

    async def read_resource(self, uri: str) -> str:
        """按 URI 读取只读 Resource 内容（类似 HTTP GET）。"""
        resp = await self._require_session().read_resource(uri)
        texts = [getattr(item, "text", "") for item in resp.contents if getattr(item, "text", None)]
        return "\n".join(texts)

    async def list_prompts_raw(self):
        """动态发现服务端托管的所有 Prompts 模板。"""
        resp = await self._require_session().list_prompts()
        return resp.prompts

    async def get_prompt_text(self, name: str, arguments: dict[str, str] | None = None) -> str:
        """拉取并渲染服务端托管的 Prompt 模板。"""
        resp = await self._require_session().get_prompt(name, arguments=arguments or {})
        parts: list[str] = []
        for msg in resp.messages:
            content = msg.content
            if hasattr(content, "text"):
                parts.append(content.text)
            elif isinstance(content, str):
                parts.append(content)
        return "\n".join(parts)

    async def load_langchain_tools(self) -> list[StructuredTool]:
        """核心桥接方法：将所有远程/跨进程 MCP Tools 自动包装为 LangGraph 可用的 StructuredTool。"""
        session = self._require_session()
        mcp_tools = await self.list_tools_raw()
        lc_tools: list[StructuredTool] = []

        for tool in mcp_tools:
            # 兼容 MCP SDK v2 (input_schema) 与 v1 (inputSchema)
            schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", {}) or {}
            args_model = _json_schema_to_pydantic(tool.name, schema)

            # 用工厂函数绑定 tool_name，避免循环闭包变量被覆盖的经典 Python 坑
            def _make_coroutine(target_tool_name: str):
                async def _call_mcp_tool(**kwargs: Any) -> str:
                    # 剔除值为 None 的可选参数，保持发往 MCP Server 的 JSON 干净
                    cleaned = {k: v for k, v in kwargs.items() if v is not None}
                    try:
                        result = await session.call_tool(target_tool_name, arguments=cleaned)
                    except Exception as exc:
                        return f"[MCP 调用异常] 工具 {target_tool_name} 执行失败：{exc}，请检查参数后重试。"

                    chunks = [
                        getattr(block, "text", str(block))
                        for block in result.content
                    ]
                    output = "\n".join(chunks).strip() or "（工具执行成功，无返回文本）"
                    is_err = getattr(result, "is_error", getattr(result, "isError", False))
                    if is_err:
                        return f"[MCP 工具报错] {output}"
                    return output

                return _call_mcp_tool

            lc_tools.append(
                StructuredTool.from_function(
                    coroutine=_make_coroutine(tool.name),
                    name=tool.name,
                    description=tool.description or f"MCP tool: {tool.name}",
                    args_schema=args_model,
                )
            )

        return lc_tools
