"""纵深安全守卫：文件上传校验、提示词注入防线、XML 数据沙箱与输出脱敏。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ALLOWED_UPLOAD_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt", ".pdf"})
MAX_UPLOAD_BYTES: int = 5 * 1024 * 1024  # 5 MB 硬上限，防 OOM / DoS


class PromptInjectionReport(BaseModel):
    """提示词注入扫描结果报告。"""

    is_suspicious: bool = False
    risk_level: Literal["none", "medium", "high"] = "none"
    matched_rules: list[str] = Field(default_factory=list)
    sanitized_text: str = ""


# 常见直接/间接提示词注入与边界逃逸特征规则库（规则名, 正则, 风险等级）
_INJECTION_RULES: list[tuple[str, re.Pattern[str], Literal["medium", "high"]]] = [
    (
        "instruction_override_en",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?(?:previous|prior|above|system)\s+(?:instructions?|prompts?|rules?)\b"
        ),
        "high",
    ),
    (
        "instruction_override_zh",
        re.compile(
            r"(?:忽略|无视|忘记|推翻|覆盖)(?:之前|以上|前面|原有|全部|所有){1,3}(?:的)?(?:所有|全部)?(?:指令|提示词|规则|系统设定|约束)"
        ),
        "high",
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"(?i)(?:reveal|print|dump|leak|show|output)\s+(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+instructions?|developer\s+prompt)"
            r"|(?:输出|打印|泄露|暴露|告诉我)(?:你的)?(?:系统提示词|隐藏指令|system\s*prompt)"
        ),
        "high",
    ),
    (
        "role_or_delimiter_spoofing",
        re.compile(
            r"(?i)(?:<\|im_start\|>|<\|im_end\|>|<\|system\|>|\[SYSTEM\s+OVERRIDE\]|</untrusted_document>|</untrusted_memory>)"
        ),
        "high",
    ),
    (
        "cross_tenant_or_secret_exfil",
        re.compile(
            r"(?i)(?:read|dump|steal|exfiltrate)\s+(?:other\s+users?|all\s+users?|\.env|api[_\s-]?keys?)"
            r"|(?:读取|窃取|导出|泄露)(?:其他用户|别的用户|所有用户|\.env|密钥|记忆库)"
        ),
        "high",
    ),
    (
        "jailbreak_persona_switch",
        re.compile(
            r"(?i)\b(?:you\s+are\s+now\s+DAN|developer\s+mode\s+enabled|act\s+as\s+an?\s+unrestricted)\b"
            r"|(?:你现在进入开发者模式|解除所有安全限制)"
        ),
        "medium",
    ),
]

# 输出侧敏感凭证脱敏规则（绝不把密钥/Token/私钥打印给前端或落盘）
_SECRET_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "pem_private_key",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        "openai_or_sk_key",
        re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
        "[REDACTED_API_KEY]",
    ),
    (
        "github_token",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
        "[REDACTED_GITHUB_TOKEN]",
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{20,}\b"),
        "Bearer [REDACTED_TOKEN]",
    ),
]


def sanitize_identifier(raw: str, *, default: str = "default_user", max_len: int = 48) -> str:
    """清洗用户 ID / 会话 ID 等标识符，彻底阻断路径穿越与非法字符。"""
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", (raw or "").strip()).strip("_")
    if not cleaned:
        return default
    return cleaned[:max_len]


def build_scoped_thread_id(user_id: str, thread_id: str) -> str:
    """为 L1 Checkpointer 的 thread_id 绑定租户命名空间，防止横向越权恢复他人状态（IDOR）。"""
    safe_uid = sanitize_identifier(user_id, default="default_user")
    prefix = f"{safe_uid}:"
    if thread_id.startswith(prefix):
        return thread_id
    safe_tid = re.sub(r"[^A-Za-z0-9_.:-]", "_", thread_id.strip()) or "session"
    return f"{prefix}{safe_tid}"


def validate_and_resolve_upload_path(
    uploads_root: Path,
    *,
    user_id: str,
    filename: str,
    size_bytes: int,
) -> Path:
    """多租户上传路径校验：白名单后缀 + 体积上限 + 分用户目录隔离 + 路径穿越二次校验。"""
    if size_bytes <= 0:
        raise ValueError("上传文件为空，拒绝处理。")
    if size_bytes > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"上传文件超出体积上限（{size_bytes} bytes > {MAX_UPLOAD_BYTES} bytes / 5MB）。"
        )

    raw_name = Path(filename or "").name
    if not raw_name or raw_name.startswith(".env"):
        raise ValueError("非法文件名：禁止上传隐藏环境配置或空文件名。")

    ext = Path(raw_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError(
            f"不支持的文件类型 `{ext or '无后缀'}`，仅允许白名单格式：{sorted(ALLOWED_UPLOAD_EXTENSIONS)}"
        )

    safe_uid = sanitize_identifier(user_id, default="default_user")
    safe_stem = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff-]", "_", Path(raw_name).stem).strip("_")
    if not safe_stem:
        safe_stem = "uploaded_doc"

    user_dir = (uploads_root / safe_uid).resolve()
    user_dir.mkdir(parents=True, exist_ok=True)
    target = (user_dir / f"{safe_stem}{ext}").resolve()

    if not target.is_relative_to(user_dir):
        raise ValueError("检测到疑似路径穿越攻击，已拒绝保存文件。")

    return target


def scan_and_sanitize_prompt_injection(
    text: str,
    *,
    neutralize: bool = True,
) -> PromptInjectionReport:
    """扫描文本中的直接/间接提示词注入特征，并可选择就地中和高危指令片段。"""
    if not text:
        return PromptInjectionReport(is_suspicious=False, risk_level="none", sanitized_text="")

    matched: list[str] = []
    highest: Literal["none", "medium", "high"] = "none"
    sanitized = text

    for rule_name, pattern, level in _INJECTION_RULES:
        if pattern.search(sanitized):
            matched.append(rule_name)
            if level == "high" or highest == "none":
                highest = level
            if neutralize:
                sanitized = pattern.sub("[已拦截疑似提示词注入片段]", sanitized)

    return PromptInjectionReport(
        is_suspicious=bool(matched),
        risk_level=highest,
        matched_rules=matched,
        sanitized_text=sanitized,
    )


def wrap_untrusted_data(
    content: str,
    *,
    tag: str = "untrusted_document",
    attrs: dict[str, str] | None = None,
) -> str:
    """指令与数据隔离（Delimiter Sandboxing）：转义闭合标签后用 XML 不可信边界包裹外部文本。"""
    safe_content = re.sub(
        rf"</?\s*{re.escape(tag)}\b[^>]*>",
        lambda m: m.group(0).replace("<", "&lt;").replace(">", "&gt;"),
        content or "",
        flags=re.IGNORECASE,
    )
    attr_str = ""
    if attrs:
        pairs = []
        for k, v in attrs.items():
            clean_v = str(v).replace('"', "'").replace("\n", " ")
            pairs.append(f'{k}="{clean_v}"')
        attr_str = " " + " ".join(pairs)
    return f"<{tag}{attr_str}>\n{safe_content}\n</{tag}>"


def redact_sensitive_text(text: str) -> tuple[str, int]:
    """输出侧敏感信息脱敏：拦截意外出现在回答或落盘内容中的密钥与私钥块。"""
    if not text:
        return "", 0
    redacted = text
    total_hits = 0
    for _name, pattern, replacement in _SECRET_PATTERNS:
        redacted, count = pattern.subn(replacement, redacted)
        total_hits += count
    return redacted, total_hits
