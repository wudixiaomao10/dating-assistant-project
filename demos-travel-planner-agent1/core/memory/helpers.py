"""记忆相关的通用辅助函数。"""

from __future__ import annotations

from typing import Any

from langgraph.config import get_config

from core.memory.user_store import user_memory_store


def get_user_id(config: dict[str, Any] | None = None) -> str | None:
    """从 LangGraph / LangChain Runnable 配置中读取 user_id。"""
    resolved = config or get_config()
    configurable = resolved.get("configurable") or {}
    user_id = str(configurable.get("user_id") or "").strip()
    return user_id or None


def load_memory_prompt_block(user_id: str | None, *, source: str | None = None) -> str:
    """加载并格式化用户长期记忆，供节点或 prompt 注入。"""
    if not user_id:
        return ""
    return user_memory_store.format_for_prompt(user_id, source=source)
