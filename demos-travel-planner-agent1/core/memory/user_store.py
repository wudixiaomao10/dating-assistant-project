"""跨会话长期用户记忆（Redis JSON 存储）。

按 user_id 持久化稳定偏好与事实，供不同 thread 之间复用。
同一 key 再次写入时会覆盖旧值，并受 max_items 上限约束。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from core.memory.redis_client import get_redis_client, require_redis_url
from core.settings import settings


@dataclass
class UserMemoryItem:
    """一条长期记忆记录。"""

    key: str
    value: str
    source: str
    updated_at: str


class UserMemoryStore:
    """跨会话用户长期记忆的读写与合并。"""

    def __init__(self) -> None:
        """初始化存储前缀与容量上限（来自 settings）。"""
        self.key_prefix = settings.user_memory_redis_key_prefix
        self.max_items = settings.user_memory_max_items
        self.ttl_seconds = settings.user_memory_ttl_seconds

    def _redis_key(self, user_id: str) -> str:
        """构造某用户的 Redis 存储键。"""
        cleaned = (user_id or "").strip()
        if not cleaned:
            raise ValueError("user_id 不能为空")
        return f"{self.key_prefix}{cleaned}"

    def list_memories(self, user_id: str, *, source: str | None = None) -> list[UserMemoryItem]:
        """读取某用户的全部长期记忆，可按 source 过滤。"""
        if not settings.memory_enabled or not settings.redis_url:
            return []
        if not (user_id or "").strip():
            return []

        try:
            raw = get_redis_client().get(self._redis_key(user_id))
        except Exception:
            # Redis 超时/不可达时降级为空列表，避免拖垮 HTTP 接口
            return []

        if not raw:
            return []

        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return []

        items: list[UserMemoryItem] = []
        for row in payload.get("memories") or []:
            if not isinstance(row, dict):
                continue
            item = UserMemoryItem(
                key=str(row.get("key") or "").strip(),
                value=str(row.get("value") or "").strip(),
                source=str(row.get("source") or "").strip(),
                updated_at=str(row.get("updated_at") or "").strip(),
            )
            if not item.key or not item.value:
                continue
            if source and item.source != source:
                continue
            items.append(item)
        return items

    def merge_memories(self, user_id: str, new_items: list[UserMemoryItem]) -> list[UserMemoryItem]:
        """合并新记忆到已有集合：同 key 覆盖，超出上限时淘汰最旧记录。"""
        if not settings.memory_enabled or not settings.redis_url:
            return []
        if not (user_id or "").strip() or not new_items:
            return self.list_memories(user_id)

        existing = {item.key: item for item in self.list_memories(user_id)}
        now = datetime.now(timezone.utc).isoformat()
        for item in new_items:
            cleaned_key = (item.key or "").strip()
            cleaned_value = (item.value or "").strip()
            if not cleaned_key or not cleaned_value:
                continue
            existing[cleaned_key] = UserMemoryItem(
                key=cleaned_key,
                value=cleaned_value,
                source=(item.source or "unknown").strip() or "unknown",
                updated_at=item.updated_at or now,
            )

        merged = sorted(existing.values(), key=lambda row: row.updated_at, reverse=True)
        merged = merged[: self.max_items]

        payload = {"memories": [asdict(row) for row in merged]}
        try:
            client = get_redis_client()
            redis_key = self._redis_key(user_id)
            client.set(redis_key, json.dumps(payload, ensure_ascii=False))
            if self.ttl_seconds > 0:
                client.expire(redis_key, self.ttl_seconds)
        except Exception:
            # 写入失败时仍返回合并结果，不阻塞对话主流程
            return merged
        return merged

    def format_for_prompt(self, user_id: str, *, source: str | None = None) -> str:
        """把长期记忆格式化为可注入 prompt 的中文文本块。"""
        items = self.list_memories(user_id, source=source)
        if not items:
            return ""
        lines = ["以下是该用户跨会话长期记忆（供参考，若与本轮输入冲突以本轮为准）："]
        for item in items:
            lines.append(f"- [{item.source}] {item.key}: {item.value}")
        return "\n".join(lines)

    def delete_user_memories(self, user_id: str) -> None:
        """删除某用户的全部长期记忆（管理/测试用）。"""
        if not settings.redis_url or not (user_id or "").strip():
            return
        try:
            get_redis_client().delete(self._redis_key(user_id))
        except Exception:
            return

    def ensure_available(self) -> None:
        """校验 Redis 可用；长期记忆写入前调用。"""
        require_redis_url()


user_memory_store = UserMemoryStore()
