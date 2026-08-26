"""LangGraph checkpointer 工厂。

按配置选择内存、Redis 或 SQLite 持久化，供约会规划 HITL 跨请求恢复使用。
"""

from __future__ import annotations

import logging
from typing import Any

from core.settings import settings

logger = logging.getLogger(__name__)

_checkpointer: Any | None = None


def create_checkpointer(force_new: bool = False) -> Any:
    """创建或返回全局 checkpointer 单例。

    参数:
        force_new: 为 True 时强制重新创建（主要用于测试）。

    返回:
        LangGraph BaseCheckpointSaver 实例。
    """
    global _checkpointer
    if _checkpointer is not None and not force_new:
        return _checkpointer

    backend = settings.date_checkpoint_backend.strip().lower()
    if backend == "redis":
        _checkpointer = _create_redis_checkpointer()
    elif backend == "sqlite":
        _checkpointer = _create_sqlite_checkpointer()
    else:
        from langgraph.checkpoint.memory import MemorySaver

        _checkpointer = MemorySaver()
        logger.info("date checkpointer backend=memory")
    return _checkpointer


def _create_redis_checkpointer() -> Any:
    """创建 Redis checkpointer；依赖未安装或未配置时回退到 MemorySaver。"""
    if not settings.redis_url:
        logger.warning("DATE_CHECKPOINT_BACKEND=redis 但未配置 REDIS_URL，回退到 MemorySaver")
        from langgraph.checkpoint.memory import MemorySaver

        return MemorySaver()
    try:
        from langgraph.checkpoint.redis import RedisSaver
    except ImportError:
        logger.warning("未安装 langgraph-checkpoint-redis，回退到 MemorySaver")
        from langgraph.checkpoint.memory import MemorySaver

        return MemorySaver()

    checkpointer = RedisSaver.from_conn_string(settings.redis_url)
    checkpointer.setup()
    logger.info("date checkpointer backend=redis")
    return checkpointer


def _create_sqlite_checkpointer() -> Any:
    """创建 SQLite checkpointer；依赖未安装时回退到 MemorySaver。"""
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError:
        logger.warning("未安装 langgraph-checkpoint-sqlite，回退到 MemorySaver")
        from langgraph.checkpoint.memory import MemorySaver

        return MemorySaver()

    db_path = settings.date_sqlite_checkpoint_path
    checkpointer = SqliteSaver.from_conn_string(str(db_path))
    logger.info("date checkpointer backend=sqlite path=%s", db_path)
    return checkpointer
