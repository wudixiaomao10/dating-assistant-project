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


def strip_memory_block_from_user_text(text: str) -> str:
    """从面向用户的展示文本中移除长期记忆块（仅保留真实追问/回复内容）。"""
    header = "以下是该用户跨会话长期记忆"
    if header not in text:
        return text.strip()

    lines = text.splitlines()
    if not lines or header not in lines[0]:
        return text.strip()

    index = 1
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line.startswith("- ["):
            index += 1
            continue
        break

    while index < len(lines) and not lines[index].strip():
        index += 1

    body = "\n".join(lines[index:]).strip()
    return body or text.strip()
