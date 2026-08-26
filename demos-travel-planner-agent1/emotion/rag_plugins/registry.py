"""RAG 插件注册表与工厂。

通过 ``EMOTION_RAG_PLUGIN`` 环境变量选择激活的插件，
新增 RAG 后端只需：实现 ``EmotionRagPlugin`` → ``@register_plugin`` 注册。
"""

from __future__ import annotations

from typing import Type

from core.settings import settings
from emotion.rag_plugins.base import EmotionRagPlugin

_PLUGIN_CLASSES: dict[str, Type[EmotionRagPlugin]] = {}
_PLUGIN_INSTANCES: dict[str, EmotionRagPlugin] = {}


def register_plugin(name: str):
    """装饰器：把插件类注册到全局注册表。"""

    def decorator(cls: Type[EmotionRagPlugin]) -> Type[EmotionRagPlugin]:
        """将插件类写入注册表并返回原类（装饰器内部逻辑）。"""
        if not issubclass(cls, EmotionRagPlugin):
            raise TypeError(f"{cls.__name__} must inherit EmotionRagPlugin")
        _PLUGIN_CLASSES[name] = cls
        cls.plugin_id = name  # type: ignore[attr-defined]
        return cls

    return decorator


def list_plugins() -> list[str]:
    """返回已注册插件 id 列表。"""
    return sorted(_PLUGIN_CLASSES.keys())


def get_rag_plugin(name: str | None = None) -> EmotionRagPlugin:
    """按名称获取插件单例；name 为空时使用 settings.emotion_rag_plugin。"""
    plugin_name = (name or settings.emotion_rag_plugin).strip()
    if plugin_name not in _PLUGIN_CLASSES:
        available = ", ".join(list_plugins()) or "(none)"
        raise ValueError(
            f"未知 RAG 插件: {plugin_name!r}。已注册: {available}"
        )
    if plugin_name not in _PLUGIN_INSTANCES:
        _PLUGIN_INSTANCES[plugin_name] = _PLUGIN_CLASSES[plugin_name]()
    return _PLUGIN_INSTANCES[plugin_name]
