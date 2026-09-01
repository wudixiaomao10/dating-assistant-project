"""统一编排服务：自动路由到约会 Agent 或情感 RAG，并流式产出事件。"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from core.llm import create_llm
from emotion.service import emotion_service
from orchestrator.date_hitl import classify_date_hitl_reply
from orchestrator.date_runner import stream_date_run, stream_date_with_auto_seed
from orchestrator.intent import IntentType, classify_intent, intent_label
from orchestrator.session import chat_sessions

DIRECT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """你是中文约会与情感助手。用户当前输入属于简单寒暄或无关闲聊。
请用一两句话友好、简洁地回应；若合适，可温和引导用户描述约会规划或情感方面的具体需求。""",
        ),
        ("human", "{input}"),
    ]
)

DATE_SIDE_QUESTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """你是中文约会规划助手。用户正在填写约会信息，系统仍在等待对方补充尚未提供的字段。

当前仍在等待用户补充：
{pending_prompt}

请先直接、简洁地回答用户的临时问题（2-5 句，可含地理/常识说明）。
回答结束后，用一句话提醒用户继续补充尚未提供的约会日期和 24 小时制时间段。
不要重新索要已经识别过的目的地，不要输出 JSON。""",
        ),
        ("human", "{input}"),
    ]
)


class ChatOrchestrator:
    """统一对话编排器：意图识别 → 分发子 Agent → 合并 SSE 事件。"""

    def create_thread(self) -> str:
        """创建新的统一会话 threadId。"""
        session = chat_sessions.create()
        return session.unified_thread_id

    def stream_chat(
        self,
        thread_id: str,
        message: str,
        *,
        user_id: str | None = None,
    ) -> Iterable[dict[str, Any]]:
        """处理一轮用户消息，自动识别意图并调用对应 Agent。"""
        clean = message.strip()
        if not clean:
            yield {"type": "error", "message": "消息不能为空"}
            return

        session = chat_sessions.get_or_create(thread_id)
        yield {"type": "ready"}

        if session.awaiting_date_resume:
            if classify_date_hitl_reply(clean) == "side_question":
                intent: IntentType = "date"
                reason = "临时问答（仍等待补充约会信息）"
                yield {
                    "type": "intent",
                    "intent": intent,
                    "label": intent_label(intent),
                    "reason": reason,
                }
                yield from self._stream_date_side_question(session, clean)
                return
            intent = "date"
            reason = "继续约会规划对话"
        else:
            intent = classify_intent(clean)
            reason = "自动识别"

        yield {
            "type": "intent",
            "intent": intent,
            "label": intent_label(intent),
            "reason": reason,
        }

        if intent == "date":
            yield from self._stream_date(session, clean, user_id=user_id)
            return

        if intent == "emotion":
            yield from self._stream_emotion(session, clean, user_id=user_id)
            return

        yield from self._stream_direct(clean)

    def _stream_date(
        self,
        session: Any,
        message: str,
        *,
        user_id: str | None,
    ) -> Iterable[dict[str, Any]]:
        """分发到约会规划 LangGraph。"""
        date_thread = session.date_thread_id

        if session.awaiting_date_resume:
            events = stream_date_run(date_thread, user_id=user_id, resume=message)
        elif not session.date_started:
            chat_sessions.mark_date_started(session.unified_thread_id)
            events = stream_date_with_auto_seed(
                date_thread,
                message,
                user_id=user_id,
                seed_first_reply=True,
            )
        else:
            # 上一轮约会流程已结束，用户发起新的规划请求：重置子线程并重新注入首句。
            chat_sessions.reset_date_flow(session.unified_thread_id)
            date_thread = session.date_thread_id
            chat_sessions.mark_date_started(session.unified_thread_id)
            events = stream_date_with_auto_seed(
                date_thread,
                message,
                user_id=user_id,
                seed_first_reply=True,
            )

        for event in events:
            if event.get("type") == "interrupt":
                chat_sessions.mark_date_interrupt(
                    session.unified_thread_id,
                    interrupt_value=event.get("value"),
                    values=event.get("values"),
                )
            elif event.get("type") == "final":
                chat_sessions.mark_date_done(session.unified_thread_id)
            yield event

        yield {"type": "done"}

    def _stream_date_side_question(
        self,
        session: Any,
        message: str,
    ) -> Iterable[dict[str, Any]]:
        """HITL 等待期间回答临时插问，不消耗 resume，并重新抛出待补充提示。"""
        pending = session.pending_date_interrupt or (
            "请补充约会地点、日期和 24 小时制时间段。"
        )
        llm = create_llm(streaming=True)
        chain = DATE_SIDE_QUESTION_PROMPT | llm | StrOutputParser()
        for chunk in chain.stream({"input": message, "pending_prompt": pending}):
            text = str(chunk or "")
            if text:
                yield {"type": "delta", "text": text}

        yield {
            "type": "awaiting_date",
            "interrupted": True,
        }
        yield {"type": "done"}

    def _stream_emotion(
        self,
        session: Any,
        message: str,
        *,
        user_id: str | None,
    ) -> Iterable[dict[str, Any]]:
        """分发到情感咨询 RAG 服务。"""
        session.active_agent = "emotion"

        for event in emotion_service.stream_chat(
            session.emotion_thread_id,
            message,
            user_id=user_id,
        ):
            if event.get("type") == "ready":
                continue
            yield event

    def _stream_direct(self, message: str) -> Iterable[dict[str, Any]]:
        """简单寒暄直答，不调用子 Agent。"""
        llm = create_llm(streaming=True)
        chain = DIRECT_PROMPT | llm | StrOutputParser()
        for chunk in chain.stream({"input": message}):
            text = str(chunk or "")
            if text:
                yield {"type": "delta", "text": text}
        yield {"type": "done"}


chat_orchestrator = ChatOrchestrator()
