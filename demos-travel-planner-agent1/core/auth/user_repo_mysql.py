"""基于 MySQL 的用户账号仓库。"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from core.auth.db import UserModel, init_db, session_scope
from core.auth.models import UserRecord, normalize_username


class MySQLUserRepository:
    """在 MySQL users 表中注册、查询用户。"""

    def __init__(self) -> None:
        """初始化时确保 users 表存在。"""
        init_db()

    def normalize_username(self, username: str) -> str:
        """规范化并校验用户名格式。"""
        return normalize_username(username)

    def get_by_id(self, user_id: str) -> UserRecord | None:
        """按 user_id 读取用户。"""
        cleaned = (user_id or "").strip()
        if not cleaned:
            return None
        with session_scope() as session:
            row = session.get(UserModel, cleaned)
            if row is None:
                return None
            return self._to_record(row)

    def get_by_username(self, username: str) -> UserRecord | None:
        """按用户名读取用户。"""
        cleaned = (username or "").strip()
        if not cleaned:
            return None
        with session_scope() as session:
            row = session.scalar(select(UserModel).where(UserModel.username == cleaned))
            if row is None:
                return None
            return self._to_record(row)

    def create_user(self, username: str, password_hash: str) -> UserRecord:
        """注册新用户；用户名冲突时抛出 ValueError。"""
        cleaned = self.normalize_username(username)
        record = UserRecord(
            user_id=f"u_{uuid.uuid4().hex}",
            username=cleaned,
            password_hash=password_hash,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        row = UserModel(
            user_id=record.user_id,
            username=record.username,
            password_hash=record.password_hash,
            created_at=record.created_at,
        )
        with session_scope() as session:
            try:
                session.add(row)
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                raise ValueError("用户名已被占用") from exc
        return record

    def _to_record(self, row: UserModel) -> UserRecord:
        """将 ORM 行转换为 UserRecord。"""
        return UserRecord(
            user_id=row.user_id,
            username=row.username,
            password_hash=row.password_hash,
            created_at=row.created_at,
        )
