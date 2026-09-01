"""统一会话状态：跟踪多 Agent 子线程与 HITL 等待状态。"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Literal

ActiveAgent = Literal["date", "emotion", "direct", None]


@dataclass
class ChatSession:
    """一次统一对话会话的状态快照。"""

    unified_thread_id: str
    date_thread_id: str
    emotion_thread_id: str
    awaiting_date_resume: bool = False
    active_agent: ActiveAgent = None
    date_started: bool = False
    pending_date_interrupt: str | None = None
    pending_date_values: dict[str, str] | None = None


class ChatSessionStore:
    """进程内会话存储，管理统一 thread 与子 Agent thread 的映射。"""

    def __init__(self) -> None:
        """初始化空会话字典。"""
        self._sessions: dict[str, ChatSession] = {}

    def create(self) -> ChatSession:
        """创建新的统一会话并登记子线程 id。"""
        unified_id = str(uuid.uuid4())
        session = ChatSession(
            unified_thread_id=unified_id,
            date_thread_id=f"{unified_id}:date",
            emotion_thread_id=f"{unified_id}:emotion",
        )
        self._sessions[unified_id] = session
        return session

    def get(self, unified_thread_id: str) -> ChatSession | None:
        """按统一 threadId 读取会话；不存在时返回 None。"""
        return self._sessions.get(unified_thread_id)

    def get_or_create(self, unified_thread_id: str) -> ChatSession:
        """读取已有会话，不存在则按给定 id 新建并登记。"""
        existing = self._sessions.get(unified_thread_id)
        if existing is not None:
            return existing
        session = ChatSession(
            unified_thread_id=unified_thread_id,
            date_thread_id=f"{unified_thread_id}:date",
            emotion_thread_id=f"{unified_thread_id}:emotion",
        )
        self._sessions[unified_thread_id] = session
        return session

    def mark_date_interrupt(
        self,
        unified_thread_id: str,
        *,
        interrupt_value: object | None = None,
        values: dict[str, object] | None = None,
    ) -> None:
        """标记约会 Agent 正在等待用户回复 HITL 追问，并缓存中断上下文。"""
        from orchestrator.date_hitl import coerce_interrupt_text
        from core.memory.helpers import strip_memory_block_from_user_text

        session = self.get_or_create(unified_thread_id)
        session.awaiting_date_resume = True
        session.active_agent = "date"
        text = strip_memory_block_from_user_text(coerce_interrupt_text(interrupt_value))
        session.pending_date_interrupt = text or session.pending_date_interrupt
        if values:
            session.pending_date_values = {
                str(key): str(value)
                for key, value in values.items()
                if value is not None and str(value).strip()
            }

    def mark_date_done(self, unified_thread_id: str) -> None:
        """标记约会 Agent 本轮执行完成，不再等待 resume。"""
        session = self.get_or_create(unified_thread_id)
        session.awaiting_date_resume = False
        session.pending_date_interrupt = None
        session.pending_date_values = None

    def mark_date_started(self, unified_thread_id: str) -> None:
        """标记约会 Agent 已启动过（用于首次自动注入用户消息）。"""
        session = self.get_or_create(unified_thread_id)
        session.date_started = True
        session.active_agent = "date"

    def reset_date_flow(self, unified_thread_id: str) -> None:
        """重置约会子线程，用于上一轮已结束后的全新规划请求。"""
        session = self.get_or_create(unified_thread_id)
        session.date_thread_id = f"{unified_thread_id}:date:{uuid.uuid4().hex[:8]}"
        session.awaiting_date_resume = False
        session.date_started = False
        session.active_agent = None
        session.pending_date_interrupt = None
        session.pending_date_values = None


chat_sessions = ChatSessionStore()
