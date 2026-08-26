"""基于 Redis 的用户账号仓库。"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict
from datetime import datetime, timezone

from core.auth.models import UserRecord, normalize_username
from core.memory.redis_client import get_redis_client, require_redis_url
from core.settings import settings


class RedisUserRepository:
    """在 Redis 中注册、查询用户。"""

    def __init__(self) -> None:
        """初始化 key 前缀。"""
        self.prefix = settings.auth_redis_key_prefix

    def _user_key(self, user_id: str) -> str:
        """用户详情 key。"""
        return f"{self.prefix}{user_id}"

    def _name_key(self, username: str) -> str:
        """用户名到 user_id 的索引 key。"""
        return f"{self.prefix}by_name:{username.lower()}"

    def normalize_username(self, username: str) -> str:
        """规范化并校验用户名格式。"""
        return normalize_username(username)

    def get_by_id(self, user_id: str) -> UserRecord | None:
        """按 user_id 读取用户。"""
        require_redis_url()
        raw = get_redis_client().get(self._user_key(user_id))
        if not raw:
            return None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return UserRecord(
            user_id=str(data.get("user_id") or ""),
            username=str(data.get("username") or ""),
            password_hash=str(data.get("password_hash") or ""),
            created_at=str(data.get("created_at") or ""),
        )

    def get_by_username(self, username: str) -> UserRecord | None:
        """按用户名读取用户。"""
        require_redis_url()
        cleaned = (username or "").strip()
        if not cleaned:
            return None
        user_id = get_redis_client().get(self._name_key(cleaned))
        if not user_id:
            return None
        return self.get_by_id(str(user_id))

    def create_user(self, username: str, password_hash: str) -> UserRecord:
        """注册新用户；用户名冲突时抛出 ValueError。"""
        require_redis_url()
        cleaned = self.normalize_username(username)
        client = get_redis_client()
        name_key = self._name_key(cleaned)
        if client.exists(name_key):
            raise ValueError("用户名已被占用")

        user_id = f"u_{uuid.uuid4().hex}"
        record = UserRecord(
            user_id=user_id,
            username=cleaned,
            password_hash=password_hash,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        client.set(self._user_key(user_id), json.dumps(asdict(record), ensure_ascii=False))
        if not client.set(name_key, user_id, nx=True):
            client.delete(self._user_key(user_id))
            raise ValueError("用户名已被占用")
        return record
