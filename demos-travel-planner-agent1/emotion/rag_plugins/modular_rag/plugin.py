"""MODULAR-RAG 插件实现类。"""

from __future__ import annotations

from typing import Any

from langchain_core.retrievers import BaseRetriever

from emotion.rag_plugins.base import EmotionRagPlugin
from emotion.rag_plugins.modular_rag.bridge import modular_collection_exists
from emotion.rag_plugins.modular_rag.indexing import build_modular_indexes
from emotion.rag_plugins.modular_rag.retriever import create_modular_retriever
from emotion.rag_plugins.registry import register_plugin


@register_plugin("modular_rag")
class ModularRagPlugin(EmotionRagPlugin):
    """MODULAR-RAG 插件：Hybrid Search + BM25 + RRF + Rerank。"""

    @property
    def name(self) -> str:
        """插件 id。"""
        return "modular_rag"

    @property
    def display_name(self) -> str:
        """展示名。"""
        return "MODULAR-RAG (Hybrid Search)"

    def collection_exists(self) -> bool:
        """集合是否已有数据。"""
        return modular_collection_exists()

    def create_retriever(self, top_k: int) -> BaseRetriever:
        """创建 Hybrid Search 检索器。"""
        return create_modular_retriever(top_k=top_k)

    def build_indexes(self, book_name: str | None = None) -> dict[str, Any]:
        """委托 IngestionPipeline 建库。"""
        return build_modular_indexes(book_name=book_name)
