"""统一记忆基础设施。

本包集中管理三类记忆能力：
- 会话消息记忆（chat_history）：多轮对话的 Human/AI 消息列表；
- 图检查点（checkpointer）：LangGraph HITL 中断/恢复与状态持久化；
- 跨会话长期记忆（user_store）：按 user_id 存储用户偏好与稳定事实。

各业务模块应从此处导入，避免在 emotion/、agent/、api/ 中重复实现 Redis 逻辑。
"""

from __future__ import annotations

from core.memory.chat_history import chat_history, trim_input_history
from core.memory.checkpointer import create_checkpointer
from core.memory.helpers import get_user_id, load_memory_prompt_block
from core.memory.user_store import UserMemoryStore, user_memory_store

__all__ = [
    "UserMemoryStore",
    "chat_history",
    "create_checkpointer",
    "get_user_id",
    "load_memory_prompt_block",
    "trim_input_history",
    "user_memory_store",
]
