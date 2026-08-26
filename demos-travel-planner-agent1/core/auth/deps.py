"""FastAPI 认证依赖与 userId 解析。"""

from __future__ import annotations

from dataclasses import dataclass

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from core.auth.jwt_tokens import decode_access_token
from core.auth.models import UserRecord
from core.auth.user_repo import user_repository

_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthUser:
    """已认证用户的轻量视图。"""

    user_id: str
    username: str


def _to_auth_user(record: UserRecord) -> AuthUser:
    """把仓库记录转成 AuthUser。"""
    return AuthUser(user_id=record.user_id, username=record.username)


def _user_from_token(token: str) -> AuthUser:
    """从 JWT 解析用户；无效则抛出 401。"""
    try:
        payload = decode_access_token(token)
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail="无效或过期的登录凭证") from exc

    user_id = str(payload.get("sub") or "").strip()
    if not user_id:
        raise HTTPException(status_code=401, detail="无效的登录凭证")

    record = user_repository.get_by_id(user_id)
    if record is None:
        raise HTTPException(status_code=401, detail="用户不存在或已被删除")
    return _to_auth_user(record)


def get_optional_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> AuthUser | None:
    """可选登录：无 token 返回 None；有 token 则必须合法。"""
    if credentials is None or not credentials.credentials:
        return None
    return _user_from_token(credentials.credentials)


def get_current_user(user: AuthUser | None = Depends(get_optional_user)) -> AuthUser:
    """强制登录：未带合法 token 时返回 401。"""
    if user is None:
        raise HTTPException(status_code=401, detail="请先登录")
    return user


def resolve_user_id(
    *,
    request_user_id: str | None,
    auth_user: AuthUser | None,
) -> str | None:
    """解析业务使用的 userId：有 JWT 时强制用登录用户，否则用请求体中的游客 id。"""
    if auth_user is not None:
        return auth_user.user_id
    cleaned = (request_user_id or "").strip()
    return cleaned or None


def extract_bearer_token(request: Request) -> str | None:
    """从 Request 头中提取 Bearer token（非依赖注入场景备用）。"""
    header = request.headers.get("Authorization") or ""
    if header.lower().startswith("bearer "):
        return header[7:].strip() or None
    return None
