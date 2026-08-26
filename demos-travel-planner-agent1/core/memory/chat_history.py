"""会话消息记忆（Redis Chat History）。

按 thread_id + key_prefix 隔离不同业务线的多轮对话历史，
供 RunnableWithMessageHistory 或节点内显式读写。
"""

from __future__ import annotations

from langchain_community.chat_message_histories import RedisChatMessageHistory

from core.settings import settings


def chat_history(thread_id: str, *, key_prefix: str | None = None) -> RedisChatMessageHistory:
    """按会话 id 获取 Redis 消息历史对象。

    参数:
        thread_id: 会话唯一标识，与 API 层的 threadId 一一对应。
        key_prefix: Redis key 前缀；默认使用全局 chat 前缀。

    异常:
        RuntimeError: 未配置 REDIS_URL 或记忆功能被关闭。
    """
    if not settings.memory_enabled:
        raise RuntimeError("记忆功能已关闭（MEMORY_ENABLED=false）。")
    if not settings.redis_url:
        raise RuntimeError("缺少 REDIS_URL。")

    prefix = key_prefix or settings.chat_redis_key_prefix
    return RedisChatMessageHistory(
        session_id=thread_id,
        url=settings.redis_url,
        key_prefix=prefix,
        ttl=settings.chat_memory_ttl_seconds,
    )


def emotion_chat_history(thread_id: str) -> RedisChatMessageHistory:
    """获取情感咨询业务的会话消息历史。"""
    return chat_history(thread_id, key_prefix=settings.emotion_redis_key_prefix)


def date_chat_history(thread_id: str) -> RedisChatMessageHistory:
    """获取约会规划业务的会话消息历史（预留，供后续节点级对话记忆使用）。"""
    return chat_history(thread_id, key_prefix=settings.date_redis_key_prefix)


def trim_input_history(inputs: dict) -> dict:
    """把输入里的 history 列表裁剪到最近 N 条，控制 LLM 上下文长度。"""
    values = dict(inputs)
    history = values.get("history")
    if isinstance(history, list):
        values["history"] = history[-settings.chat_memory_window_messages :]
    return values
