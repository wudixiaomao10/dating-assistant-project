"""情感咨询 RAG 插件抽象基类。

定义所有 RAG 后端插件必须实现的接口，约会助手核心（service / API）
只依赖此接口，不直接耦合具体 RAG 实现。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from langchain_core.retrievers import BaseRetriever


class EmotionRagPlugin(ABC):
    """情感咨询 RAG 插件基类：建库 + 检索 + 就绪探测。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """插件唯一标识名（与 EMOTION_RAG_PLUGIN 环境变量对应）。"""

    @property
    @abstractmethod
    def display_name(self) -> str:
        """插件展示名（日志 / API 响应用）。"""

    @abstractmethod
    def collection_exists(self) -> bool:
        """判断知识库是否已建好且可用于检索。"""

    @abstractmethod
    def create_retriever(self, top_k: int) -> BaseRetriever:
        """创建 LangChain 检索器，供 RAG 链 ``| retriever`` 使用。"""

    @abstractmethod
    def build_indexes(self, book_name: str | None = None) -> dict[str, Any]:
        """构建或更新向量索引，返回与 API 兼容的结果字典。"""
