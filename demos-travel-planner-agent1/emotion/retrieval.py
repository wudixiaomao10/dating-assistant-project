"""情感咨询检索层（RAG 插件门面）。

对外保留原有函数名，内部委托 ``emotion.rag_plugins`` 中当前激活的插件。
切换 RAG 后端只需改 ``EMOTION_RAG_PLUGIN`` 环境变量。
"""

from __future__ import annotations

from langchain_core.retrievers import BaseRetriever

from emotion.rag_plugins import get_rag_plugin

__all__ = [
    "emotion_collection_exists",
    "create_multi_query_retriever",
]


def emotion_collection_exists() -> bool:
    """判断当前插件的知识库是否已就绪。"""
    return get_rag_plugin().collection_exists()


def create_multi_query_retriever(top_k: int) -> BaseRetriever:
    """创建当前插件的 LangChain 检索器。"""
    return get_rag_plugin().create_retriever(top_k=top_k)
