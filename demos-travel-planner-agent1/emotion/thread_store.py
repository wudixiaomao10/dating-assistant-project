"""情感咨询会话索引（按用户记录 thread，便于继续历史对话）。

Redis 结构：
- ZSET `emotion:threads:user:{userId}`：member=threadId，score=更新时间戳（秒）
- HASH `emotion:thread:meta:{threadId}`：userId / title / createdAt / updatedAt

兼容说明：Windows 常见 Redis 3.2 不支持一次 HSET 多个 field，需逐字段写入。
"""

from __future__ import annotations  # 允许延迟注解

import time  # 生成排序用的时间戳
from dataclasses import dataclass  # 会话摘要数据结构
from datetime import datetime, timezone  # ISO 时间字符串

from core.memory.redis_client import get_redis_client  # 共享 Redis 客户端
from core.settings import settings  # 读取 memory_enabled / redis_url / TTL


@dataclass
class EmotionThreadSummary:
    """单条会话摘要，供列表接口返回。"""

    thread_id: str  # 会话 id
    title: str  # 展示标题（通常取首条用户消息摘要）
    created_at: str  # 创建时间 ISO
    updated_at: str  # 最近活跃时间 ISO


def _hset_fields(client, key: str, fields: dict[str, str]) -> None:
    """逐字段 HSET，兼容 Redis 3.x（不支持一次写入多个 field）。"""
    for field, value in fields.items():
        client.hset(key, field, value)


class EmotionThreadStore:
    """按用户维护情感咨询会话列表与元数据。"""

    def __init__(self) -> None:
        """初始化 Redis key 前缀与 TTL。"""
        self.user_index_prefix = "emotion:threads:user:"  # 用户会话 ZSET 前缀
        self.meta_prefix = "emotion:thread:meta:"  # 单会话元数据 HASH 前缀
        self.ttl_seconds = settings.chat_memory_ttl_seconds  # 与聊天记忆同 TTL

    def _user_key(self, user_id: str) -> str:
        """构造某用户的会话索引 Redis key。"""
        return f"{self.user_index_prefix}{user_id.strip()}"

    def _meta_key(self, thread_id: str) -> str:
        """构造某会话元数据 Redis key。"""
        return f"{self.meta_prefix}{thread_id.strip()}"

    def _now_iso(self) -> str:
        """返回当前 UTC 时间的 ISO 字符串。"""
        return datetime.now(timezone.utc).isoformat()

    def _enabled(self) -> bool:
        """记忆未启用或未配置 Redis 时，会话索引不可用。"""
        return bool(settings.memory_enabled and settings.redis_url)

    def create_thread(self, user_id: str, thread_id: str, *, title: str = "新的咨询") -> EmotionThreadSummary:
        """登记一条新会话到指定用户的索引中。"""
        if not self._enabled():
            raise RuntimeError("记忆功能未启用，无法保存会话记录。")
        cleaned_user = (user_id or "").strip()
        cleaned_thread = (thread_id or "").strip()
        if not cleaned_user or not cleaned_thread:
            raise ValueError("user_id 与 thread_id 不能为空")

        now_iso = self._now_iso()
        now_ts = time.time()
        client = get_redis_client()
        meta_key = self._meta_key(cleaned_thread)
        user_key = self._user_key(cleaned_user)
        safe_title = title.strip() or "新的咨询"

        _hset_fields(
            client,
            meta_key,
            {
                "userId": cleaned_user,
                "title": safe_title,
                "createdAt": now_iso,
                "updatedAt": now_iso,
            },
        )
        client.zadd(user_key, {cleaned_thread: now_ts})
        if self.ttl_seconds > 0:
            client.expire(meta_key, self.ttl_seconds)
            client.expire(user_key, self.ttl_seconds)

        return EmotionThreadSummary(
            thread_id=cleaned_thread,
            title=safe_title,
            created_at=now_iso,
            updated_at=now_iso,
        )

    def touch_thread(self, user_id: str, thread_id: str, *, title: str | None = None) -> None:
        """更新会话活跃时间；若尚无标题且传入 title，则写入标题。

        若会话尚未登记（例如旧数据），会自动补登记到该用户下。
        """
        if not self._enabled():
            return
        cleaned_user = (user_id or "").strip()
        cleaned_thread = (thread_id or "").strip()
        if not cleaned_user or not cleaned_thread:
            return

        try:
            client = get_redis_client()
            meta_key = self._meta_key(cleaned_thread)
            user_key = self._user_key(cleaned_user)
            existing = client.hgetall(meta_key)

            if not existing:
                self.create_thread(cleaned_user, cleaned_thread, title=(title or "新的咨询"))
                return

            owner = str(existing.get("userId") or "").strip()
            if owner and owner != cleaned_user:
                # 不属于当前用户：不改写他人会话
                return

            now_iso = self._now_iso()
            updates: dict[str, str] = {"updatedAt": now_iso, "userId": cleaned_user}
            current_title = str(existing.get("title") or "").strip()
            if title and (not current_title or current_title == "新的咨询"):
                updates["title"] = title.strip()[:40]

            _hset_fields(client, meta_key, updates)
            client.zadd(user_key, {cleaned_thread: time.time()})
            if self.ttl_seconds > 0:
                client.expire(meta_key, self.ttl_seconds)
                client.expire(user_key, self.ttl_seconds)
        except Exception:
            return

    def list_threads(self, user_id: str, *, limit: int = 50) -> list[EmotionThreadSummary]:
        """按最近活跃倒序列出某用户的会话。"""
        if not self._enabled():
            return []
        cleaned_user = (user_id or "").strip()
        if not cleaned_user:
            return []

        try:
            client = get_redis_client()
            thread_ids = client.zrevrange(self._user_key(cleaned_user), 0, max(limit, 1) - 1)
        except Exception:
            return []

        results: list[EmotionThreadSummary] = []
        for thread_id in thread_ids:
            try:
                meta = client.hgetall(self._meta_key(thread_id))
            except Exception:
                continue
            if not meta:
                continue
            results.append(
                EmotionThreadSummary(
                    thread_id=str(thread_id),
                    title=str(meta.get("title") or "新的咨询"),
                    created_at=str(meta.get("createdAt") or ""),
                    updated_at=str(meta.get("updatedAt") or ""),
                )
            )
        return results

    def get_owner(self, thread_id: str) -> str | None:
        """读取会话所属 userId；不存在则返回 None。"""
        if not self._enabled():
            return None
        cleaned = (thread_id or "").strip()
        if not cleaned:
            return None
        try:
            meta = get_redis_client().hgetall(self._meta_key(cleaned))
        except Exception:
            return None
        owner = str(meta.get("userId") or "").strip()
        return owner or None


def make_title_from_message(message: str) -> str:
    """用首条用户消息生成会话标题。"""
    text = " ".join((message or "").strip().split())
    if not text:
        return "新的咨询"
    return text if len(text) <= 40 else f"{text[:40]}…"


# 模块级单例，供 service / routes 复用
emotion_thread_store = EmotionThreadStore()
