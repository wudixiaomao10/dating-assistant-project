"""统一多 Agent 对话 HTTP 接口。

对外提供单一入口（前缀 /api/chat）：
- POST /threads          创建统一会话
- POST /stream            自动识别意图并流式回复（SSE）
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from api.schemas import UnifiedChatRequest
from api.sse import sse
from core.auth.deps import AuthUser, get_optional_user, resolve_user_id
from orchestrator.service import chat_orchestrator


router = APIRouter(prefix="/api/chat")


@router.post("/threads")
def create_unified_thread() -> dict[str, str]:
    """创建新的统一对话会话，返回 threadId。"""
    return {"threadId": chat_orchestrator.create_thread()}


@router.post("/stream")
def stream_unified_chat(
    req: UnifiedChatRequest,
    auth_user: AuthUser | None = Depends(get_optional_user),
) -> StreamingResponse:
    """流式统一对话：自动识别意图，按需调用约会 Agent 或情感 RAG。"""
    if not req.threadId:
        raise HTTPException(status_code=400, detail="threadId required")
    clean = (req.message or "").strip()
    if not clean:
        raise HTTPException(status_code=400, detail="message required")

    effective_user_id = resolve_user_id(request_user_id=req.userId, auth_user=auth_user)

    def event_stream():
        """将编排器事件逐条转为 SSE。"""
        for event in chat_orchestrator.stream_chat(
            req.threadId,
            clean,
            user_id=effective_user_id,
        ):
            yield sse(event)

    return StreamingResponse(event_stream(), media_type="text/event-stream")
