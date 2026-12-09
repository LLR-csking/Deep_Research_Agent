"""DeepResearch v2.0 纵深安全防御模块（Security Guard）。

覆盖四大核心安全面：
1. 上传文件安全校验（白名单后缀、体积上限、路径穿越防护）；
2. 多租户命名空间隔离（L1 thread_id 绑定 user_id 防横向越权 IDOR）；
3. 直接/间接提示词注入检测 + XML 不可信数据沙箱隔离（Delimiter Sandboxing）；
4. 输出侧敏感凭证/PII 脱敏防泄露（Output Redaction）。
"""

from deep_research.security.guard import (
    ALLOWED_UPLOAD_EXTENSIONS,
    MAX_UPLOAD_BYTES,
    PromptInjectionReport,
    build_scoped_thread_id,
    redact_sensitive_text,
    sanitize_identifier,
    scan_and_sanitize_prompt_injection,
    validate_and_resolve_upload_path,
    wrap_untrusted_data,
)

__all__ = [
    "ALLOWED_UPLOAD_EXTENSIONS",
    "MAX_UPLOAD_BYTES",
    "PromptInjectionReport",
    "build_scoped_thread_id",
    "redact_sensitive_text",
    "sanitize_identifier",
    "scan_and_sanitize_prompt_injection",
    "validate_and_resolve_upload_path",
    "wrap_untrusted_data",
]
