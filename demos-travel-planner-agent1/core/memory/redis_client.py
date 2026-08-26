"""共享 Redis 客户端工厂。

全项目记忆相关模块共用同一连接池，避免重复创建 Redis 客户端。
连接失败时缩短超时，避免接口长时间挂起后 500。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from core.settings import settings

if TYPE_CHECKING:
    import redis

_client: redis.Redis | None = None


def require_redis_url() -> str:
    """返回已配置的 Redis 连接串，未配置时抛出 RuntimeError。"""
    if not settings.redis_url:
        raise RuntimeError("缺少 REDIS_URL，无法使用 Redis 记忆功能。")
    return settings.redis_url


def get_redis_client() -> redis.Redis:
    """获取全局 Redis 客户端单例（decode_responses=True，便于读写 JSON 字符串）。

    socket_connect_timeout / socket_timeout 限制在数秒内失败，避免远程不可达时拖死请求。
    """
    global _client
    if _client is None:
        import redis

        _client = redis.from_url(
            require_redis_url(),
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=3,
            retry_on_timeout=False,
        )
    return _client


def reset_redis_client() -> None:
    """清空单例，便于切换 REDIS_URL 或连接失败后重建。"""
    global _client
    if _client is not None:
        try:
            _client.close()
        except Exception:
            pass
    _client = None
