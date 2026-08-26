"""向后兼容：情感咨询会话记忆已迁移至 core.memory。

新代码请直接使用 core.memory.chat_history 等接口。
"""

from __future__ import annotations

from core.memory.chat_history import emotion_chat_history as chat_history, trim_input_history

__all__ = ["chat_history", "trim_input_history"]
