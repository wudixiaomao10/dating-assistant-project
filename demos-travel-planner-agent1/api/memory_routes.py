"""统一记忆管理 HTTP 接口。

提供跨会话长期记忆的查询与清理，便于前端展示或调试。
带 JWT 时只能访问本人记忆；游客可查询自己的匿名 userId。
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from core.auth.deps import AuthUser, get_optional_user
from core.memory.user_store import user_memory_store

router = APIRouter(prefix="/api/memory")


class UserMemoryResponse(BaseModel):
    """用户长期记忆查询响应。"""

    userId: str
    memories: list[dict[str, Any]]


def _assert_memory_access(user_id: str, auth_user: AuthUser | None) -> str:
    """校验记忆访问权限：登录用户只能访问自己的 userId。"""
    cleaned = (user_id or "").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="user_id required")
    if auth_user is not None and cleaned != auth_user.user_id:
        raise HTTPException(status_code=403, detail="无权访问其他用户的记忆")
    return cleaned


@router.get("/users/{user_id}", response_model=UserMemoryResponse)
def get_user_memories(
    user_id: str,
    source: str | None = None,
    auth_user: AuthUser | None = Depends(get_optional_user),
) -> UserMemoryResponse:
    """查询某用户的跨会话长期记忆列表。"""
    cleaned = _assert_memory_access(user_id, auth_user)
    items = user_memory_store.list_memories(cleaned, source=source)
    return UserMemoryResponse(
        userId=cleaned,
        memories=[
            {
                "key": item.key,
                "value": item.value,
                "source": item.source,
                "updatedAt": item.updated_at,
            }
            for item in items
        ],
    )


@router.delete("/users/{user_id}")
def delete_user_memories(
    user_id: str,
    auth_user: AuthUser | None = Depends(get_optional_user),
) -> dict[str, str]:
    """删除某用户的全部跨会话长期记忆。"""
    cleaned = _assert_memory_access(user_id, auth_user)
    user_memory_store.delete_user_memories(cleaned)
    return {"status": "ok", "userId": cleaned}
