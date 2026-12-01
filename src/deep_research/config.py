"""全局配置模块：统一管理对话 LLM（智谱）与 Embedding（千问/智谱 OpenAI 兼容接口）客户端。"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from openai import OpenAI

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # 对话模型配置（默认智谱 OpenAI 兼容接口）
    api_key: str = os.getenv("OPENAI_API_KEY", "")
    base_url: str = os.getenv("OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/")
    model_name: str = os.getenv("MODEL_NAME", "glm-4-flash")

    # Embedding 模型配置（优先读取独立的 EMBEDDING_*，未配置时自动回退到主接口 + embedding-3）
    embedding_api_key: str = os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    embedding_base_url: str = os.getenv("EMBEDDING_BASE_URL") or os.getenv(
        "OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/"
    )
    # 兼容 .env.example 中的 EMBEDDING_MODE 以及标准命名 EMBEDDING_MODEL
    embedding_model: str = (
        os.getenv("EMBEDDING_MODEL") or os.getenv("EMBEDDING_MODE") or "embedding-3"
    )

    def validate(self) -> None:
        if not self.api_key or self.api_key == "your_zhipu_api_key_here":
            raise ValueError(
                "未检测到有效的 OPENAI_API_KEY！请复制 .env.example 为 .env 并填入你的真实 API Key。"
            )

    def validate_embedding(self) -> None:
        if not self.embedding_api_key or self.embedding_api_key == "your_zhipu_api_key_here":
            raise ValueError(
                "未检测到有效的 EMBEDDING_API_KEY（或 OPENAI_API_KEY）！请检查 .env 配置。"
            )


settings = Settings()


def get_openai_client() -> OpenAI:
    """获取原生 OpenAI SDK 客户端（对话模型）。"""
    settings.validate()
    return OpenAI(api_key=settings.api_key, base_url=settings.base_url)


def get_embedding_client() -> OpenAI:
    """获取 Embedding 专用 OpenAI SDK 客户端（兼容千问/智谱/OpenAI 接口）。"""
    settings.validate_embedding()
    return OpenAI(api_key=settings.embedding_api_key, base_url=settings.embedding_base_url)


def get_chat_llm(temperature: float = 0.2) -> ChatOpenAI:
    """获取 LangChain/LangGraph 兼容的 ChatOpenAI 客户端。"""
    settings.validate()
    return ChatOpenAI(
        model=settings.model_name,
        api_key=settings.api_key,
        base_url=settings.base_url,
        temperature=temperature,
    )


def chat_complete_text(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    reasoning_effort: str | None = "low",
) -> str:
    """统一同步对话调用封装：支持推理模型快慢思考分级路由（默认 low 大幅提速），不兼容模型自动回退。"""
    client = get_openai_client()
    kwargs: dict = {
        "model": settings.model_name,
        "messages": messages,
        "temperature": temperature,
    }
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort

    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception as exc:
        # 若切换至非推理模型不支持 reasoning_effort，自动去掉该参数重试一次
        if reasoning_effort and "reasoning_effort" in str(exc).lower():
            kwargs.pop("reasoning_effort", None)
            resp = client.chat.completions.create(**kwargs)
        else:
            raise
    return (resp.choices[0].message.content or "").strip()
