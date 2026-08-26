"""MODULAR-RAG 插件：桥接层（路径、配置、集合探测）。"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from core.settings import settings


def modular_rag_root() -> Path:
    """返回 MODULAR-RAG 项目根目录绝对路径。"""
    return settings.modular_rag_root.resolve()


def modular_rag_config_path() -> Path:
    """返回 MODULAR-RAG 的 settings.yaml 路径。"""
    if settings.modular_rag_config:
        return Path(settings.modular_rag_config).resolve()
    return modular_rag_root() / "config" / "settings.yaml"


def ensure_modular_rag_importable() -> Path:
    """确保 MODULAR-RAG 可 import（优先已安装包，否则加入 sys.path）。"""
    try:
        import src.core.settings  # noqa: F401

        return modular_rag_root()
    except ImportError:
        root = modular_rag_root()
        root_str = str(root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        return root


@lru_cache(maxsize=1)
def load_modular_settings() -> Any:
    """加载并缓存 MODULAR-RAG Settings。"""
    ensure_modular_rag_importable()
    from src.core.settings import load_settings

    config_path = modular_rag_config_path()
    if not config_path.exists():
        raise FileNotFoundError(f"MODULAR-RAG 配置文件不存在: {config_path}")
    return load_settings(str(config_path))


def modular_collection_name() -> str:
    """返回当前使用的 MODULAR-RAG 集合名。"""
    return settings.modular_rag_collection


def modular_collection_exists(collection: str | None = None) -> bool:
    """判断 MODULAR-RAG 集合是否已有数据。"""
    effective_collection = collection or modular_collection_name()
    try:
        modular_settings = load_modular_settings()
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory

        vector_store = VectorStoreFactory.create(
            modular_settings,
            collection_name=effective_collection,
        )
        stats = vector_store.get_collection_stats()
        return int(stats.get("count", 0)) > 0
    except Exception:
        return False
