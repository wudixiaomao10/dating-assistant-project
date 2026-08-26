"""认证相关 HTTP 接口：注册、登录、查询当前用户。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from core.auth.deps import AuthUser, get_current_user
from core.auth.jwt_tokens import create_access_token
from core.auth.passwords import hash_password, verify_password
from core.auth.user_repo import user_repository

router = APIRouter(prefix="/api/auth")


class AuthCredentials(BaseModel):
    """注册 / 登录请求体。"""

    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=6, max_length=128)


class AuthResponse(BaseModel):
    """认证成功响应。"""

    token: str
    userId: str
    username: str


class MeResponse(BaseModel):
    """当前登录用户信息。"""

    userId: str
    username: str


@router.post("/register", response_model=AuthResponse)
def register(req: AuthCredentials) -> AuthResponse:
    """注册新用户并返回 JWT。"""
    try:
        record = user_repository.create_user(req.username, hash_password(req.password))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"用户存储不可用: {exc}") from exc

    token = create_access_token(user_id=record.user_id, username=record.username)
    return AuthResponse(token=token, userId=record.user_id, username=record.username)


@router.post("/login", response_model=AuthResponse)
def login(req: AuthCredentials) -> AuthResponse:
    """用户名密码登录并返回 JWT。"""
    try:
        record = user_repository.get_by_username(req.username)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"用户存储不可用: {exc}") from exc

    if record is None or not verify_password(req.password, record.password_hash):
        raise HTTPException(status_code=401, detail="用户名或密码错误")

    token = create_access_token(user_id=record.user_id, username=record.username)
    return AuthResponse(token=token, userId=record.user_id, username=record.username)


@router.get("/me", response_model=MeResponse)
def me(user: AuthUser = Depends(get_current_user)) -> MeResponse:
    """返回当前 JWT 对应用户。"""
    return MeResponse(userId=user.user_id, username=user.username)
