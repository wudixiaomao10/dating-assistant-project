"""情感咨询 RAG 插件系统。

用法::

    from emotion.rag_plugins import get_rag_plugin

    plugin = get_rag_plugin()          # 读取 EMOTION_RAG_PLUGIN
    plugin.collection_exists()
    plugin.create_retriever(top_k=4)
    plugin.build_indexes()

新增插件步骤见 ``README.md``。
"""

from emotion.rag_plugins.base import EmotionRagPlugin
from emotion.rag_plugins.registry import get_rag_plugin, list_plugins, register_plugin

# 导入各插件包以触发 @register_plugin 注册
from emotion.rag_plugins import modular_rag as modular_rag  # noqa: F401

__all__ = [
    "EmotionRagPlugin",
    "get_rag_plugin",
    "list_plugins",
    "register_plugin",
]
