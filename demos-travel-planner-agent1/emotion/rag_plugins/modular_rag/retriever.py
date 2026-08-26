"""MODULAR-RAG 插件：Hybrid Search + Rerank 检索适配。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from emotion.rag_plugins.modular_rag.bridge import (
    ensure_modular_rag_importable,
    load_modular_settings,
    modular_collection_name,
)


def retrieval_result_to_document(result: Any) -> Document:
    """把 MODULAR-RAG RetrievalResult 转为 LangChain Document。"""
    metadata = dict(result.metadata or {})
    source_path = metadata.get("source_path", metadata.get("source", ""))
    source = Path(source_path) if source_path else None
    page_num = metadata.get("page_num", metadata.get("page", ""))
    page_end = metadata.get("page_end", page_num)

    return Document(
        page_content=result.text or "",
        metadata={
            "book_name": metadata.get("title", source.stem if source else "未知书籍"),
            "file_name": source.name if source else "unknown",
            "page_start": page_num,
            "page_end": page_end,
            "chunk_id": result.chunk_id,
            "score": result.score,
        },
    )


class _ModularRagSearchBackend:
    """MODULAR-RAG 检索后端（按集合懒加载 + 缓存）。"""

    _cache: dict[str, _ModularRagSearchBackend] = {}

    def __init__(self, collection: str) -> None:
        """初始化后端，检索组件在首次 search 时加载。"""
        self.collection = collection
        self._hybrid_search: Any = None
        self._reranker: Any = None

    @classmethod
    def for_collection(cls, collection: str) -> _ModularRagSearchBackend:
        """获取或创建指定集合的后端缓存实例。"""
        if collection not in cls._cache:
            cls._cache[collection] = cls(collection)
        return cls._cache[collection]

    def _ensure_initialized(self) -> None:
        """懒加载 HybridSearch、BM25、Reranker 等组件。"""
        if self._hybrid_search is not None:
            return

        ensure_modular_rag_importable()
        modular_settings = load_modular_settings()

        from src.core.query_engine.dense_retriever import create_dense_retriever
        from src.core.query_engine.hybrid_search import create_hybrid_search
        from src.core.query_engine.query_processor import QueryProcessor
        from src.core.query_engine.reranker import create_core_reranker
        from src.core.query_engine.sparse_retriever import create_sparse_retriever
        from src.core.settings import resolve_path
        from src.ingestion.storage.bm25_indexer import BM25Indexer
        from src.libs.embedding.embedding_factory import EmbeddingFactory
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory

        vector_store = VectorStoreFactory.create(
            modular_settings,
            collection_name=self.collection,
        )
        embedding_client = EmbeddingFactory.create(modular_settings)
        dense_retriever = create_dense_retriever(
            settings=modular_settings,
            embedding_client=embedding_client,
            vector_store=vector_store,
        )
        bm25_indexer = BM25Indexer(
            index_dir=str(resolve_path(f"data/db/bm25/{self.collection}")),
        )
        sparse_retriever = create_sparse_retriever(
            settings=modular_settings,
            bm25_indexer=bm25_indexer,
            vector_store=vector_store,
        )
        sparse_retriever.default_collection = self.collection

        query_processor = QueryProcessor()
        self._hybrid_search = create_hybrid_search(
            settings=modular_settings,
            query_processor=query_processor,
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
        )
        self._reranker = create_core_reranker(settings=modular_settings)

    def search(self, query: str, top_k: int) -> list[Any]:
        """执行 Hybrid Search，并在启用时做 Rerank。"""
        self._ensure_initialized()
        use_rerank = self._reranker is not None and self._reranker.is_enabled
        initial_top_k = top_k * 2 if use_rerank else top_k

        results = self._hybrid_search.search(
            query=query,
            top_k=initial_top_k,
            filters=None,
            return_details=False,
        )
        if not results:
            return []

        if use_rerank:
            try:
                rerank_result = self._reranker.rerank(
                    query=query,
                    results=results,
                    top_k=top_k,
                )
                return rerank_result.results
            except Exception:
                return results[:top_k]

        return results[:top_k]


class ModularRagRetriever(BaseRetriever):
    """LangChain Retriever：内部调用 MODULAR-RAG Hybrid Search。"""

    top_k: int = 5
    collection: str = "knowledge_hub"

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        """检索相关片段并转为 LangChain Document。"""
        backend = _ModularRagSearchBackend.for_collection(self.collection)
        raw_results = backend.search(query=query, top_k=self.top_k)
        return [retrieval_result_to_document(item) for item in raw_results]


def create_modular_retriever(top_k: int, collection: str | None = None) -> ModularRagRetriever:
    """创建 MODULAR-RAG 检索器。"""
    effective_collection = collection or modular_collection_name()
    return ModularRagRetriever(top_k=top_k, collection=effective_collection)
