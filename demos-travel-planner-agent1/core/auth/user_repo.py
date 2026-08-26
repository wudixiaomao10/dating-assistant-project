"""用户仓库工厂：按配置选择 Redis 或 MySQL 后端。"""

from __future__ import annotations

import logging
from typing import Protocol

from core.auth.models import UserRecord
from core.settings import settings

logger = logging.getLogger(__name__)

_user_repository = None


class UserRepository(Protocol):
    """用户仓库统一接口。"""

    def normalize_username(self, username: str) -> str:
        """规范化并校验用户名。"""
        ...

    def get_by_id(self, user_id: str) -> UserRecord | None:
        """按 user_id 查询用户。"""
        ...

    def get_by_username(self, username: str) -> UserRecord | None:
        """按用户名查询用户。"""
        ...

    def create_user(self, username: str, password_hash: str) -> UserRecord:
        """创建新用户。"""
        ...


def create_user_repository() -> UserRepository:
    """根据 AUTH_BACKEND 创建用户仓库实例。"""
    backend = settings.auth_backend.strip().lower()
    if backend == "mysql":
        from core.auth.user_repo_mysql import MySQLUserRepository

        logger.info("auth user backend=mysql")
        return MySQLUserRepository()
    from core.auth.user_repo_redis import RedisUserRepository

    logger.info("auth user backend=redis")
    return RedisUserRepository()


def get_user_repository() -> UserRepository:
    """懒加载用户仓库，避免启动时因数据库连不上拖垮整个 API。"""
    global _user_repository
    if _user_repository is None:
        _user_repository = create_user_repository()
    return _user_repository


class _LazyUserRepository:
    """代理对象：首次真正访问时才连接 Redis/MySQL。"""

    def normalize_username(self, username: str) -> str:
        """规范化并校验用户名。"""
        return get_user_repository().normalize_username(username)

    def get_by_id(self, user_id: str) -> UserRecord | None:
        """按 user_id 查询用户。"""
        return get_user_repository().get_by_id(user_id)

    def get_by_username(self, username: str) -> UserRecord | None:
        """按用户名查询用户。"""
        return get_user_repository().get_by_username(username)

    def create_user(self, username: str, password_hash: str) -> UserRecord:
        """创建新用户。"""
        return get_user_repository().create_user(username, password_hash)


user_repository = _LazyUserRepository()
