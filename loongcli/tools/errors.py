from __future__ import annotations

import math

_DEFAULT_RETRY_AFTER = 0.5
_MAX_RETRY_AFTER = 60.0


def _sanitize_retry_after(value: object) -> float:
    """将 retry_after 钳制在 [0.0, 60.0] 的有限浮点数：
    防止 NaN 在 asyncio.sleep 中抛未捕获 ValueError 击穿 AgentLoop，防止 +inf 永久挂死。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _DEFAULT_RETRY_AFTER
    f = float(value)
    if math.isnan(f):
        return _DEFAULT_RETRY_AFTER
    if f < 0.0:
        return 0.0
    return min(f, _MAX_RETRY_AFTER)


class ToolError(Exception):
    """Raised by tools for errors the Agent layer can act on.

    Attributes:
        message: Human-readable error message (shown to LLM after retries exhausted).
        retryable: Whether the agent should retry the tool call once.
        retry_after: Seconds to wait before retry.
    """

    def __init__(self, message: str, retryable: bool = True, retry_after: float = _DEFAULT_RETRY_AFTER):
        clean_msg = str(message).strip() if message is not None else ""
        if not clean_msg:
            clean_msg = "工具执行异常"
        super().__init__(clean_msg)
        self.message = clean_msg
        self.retryable = bool(retryable)
        self.retry_after = _sanitize_retry_after(retry_after)
