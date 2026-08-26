"""认证模块：密码哈希、JWT、用户仓库与 FastAPI 依赖。"""

from __future__ import annotations

from core.auth.deps import AuthUser, get_current_user, get_optional_user, resolve_user_id
from core.auth.models import UserRecord
from core.auth.user_repo import user_repository

__all__ = [
    "AuthUser",
    "UserRecord",
    "get_current_user",
    "get_optional_user",
    "resolve_user_id",
    "user_repository",
]
