"""Day 1 核心模块 A：轻量级 ToolRegistry（对应 Hello-Agents Ch7 精华）。

面试核心考点：
1. Schema 自动化：基于 Pydantic BaseModel 自动生成 OpenAI Function Calling 的 JSON Schema，避免手写 JSON 出错。
2. 工具执行异常自愈：工具报错（JSON 解析失败、参数校验失败、网络超时等）绝不能直接让整个 Agent 进程崩溃，
   而是将可读的错误信息封装回 Observation（role="tool"），交给 LLM 自我修正参数后重试。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ValidationError


@dataclass
class ToolSpec:
    name: str
    description: str
    args_schema: type[BaseModel]
    func: Callable[..., Any]

    def to_openai_tool(self) -> dict[str, Any]:
        """转换为 OpenAI 原生 Function Calling 要求的 tools Schema。"""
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
    """统一管理工具注册、Schema 导出与安全容错执行。"""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(
        self,
        *,
        name: str,
        description: str,
        args_schema: type[BaseModel],
        func: Callable[..., Any],
    ) -> None:
        self._tools[name] = ToolSpec(
            name=name,
            description=description,
            args_schema=args_schema,
            func=func,
        )

    def get_openai_tools(self) -> list[dict[str, Any]]:
        return [spec.to_openai_tool() for spec in self._tools.values()]

    def execute_safely(self, tool_name: str, raw_arguments: str) -> str:
        """安全执行工具：任何异常都转为可读错误文本，支持 LLM 自愈重试。"""
        spec = self._tools.get(tool_name)
        if spec is None:
            available = ", ".join(self._tools.keys())
            return f"[ToolError] 未知工具 '{tool_name}'。当前可用工具：{available}"

        # 1. JSON 解析容错（LLM 偶尔会输出不合法 JSON）
        try:
            parsed_args = json.loads(raw_arguments) if raw_arguments else {}
        except json.JSONDecodeError as e:
            return f"[ToolError] 参数 JSON 解析失败：{e}。请严格输出合法 JSON 对象并重试。"

        # 2. Pydantic 参数类型与约束校验（触发 LLM 自我修正参数）
        try:
            validated = spec.args_schema.model_validate(parsed_args)
        except ValidationError as e:
            return f"[ToolError] 参数校验失败：{e}。请根据工具参数定义修正后重试。"

        # 3. 运行时异常兜底（网络超时、外部 API 异常等）
        try:
            result = spec.func(**validated.model_dump())
            return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        except Exception as e:
            return f"[ToolError] 工具 '{tool_name}' 执行异常（{type(e).__name__}: {e}）。请调整参数或换用其他方案。"
