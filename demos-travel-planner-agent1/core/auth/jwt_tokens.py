"""JWT 签发与解析。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import jwt

from core.settings import settings


def create_access_token(*, user_id: str, username: str) -> str:
    """签发访问令牌，payload 含 sub=user_id 与 username。"""
    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "sub": user_id,
        "username": username,
        "iat": now,
        "exp": now + timedelta(hours=settings.jwt_expire_hours),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")


def decode_access_token(token: str) -> dict[str, Any]:
    """解析并校验 JWT，失败时抛出 jwt 相关异常。"""
    return jwt.decode(token, settings.jwt_secret, algorithms=["HS256"])
