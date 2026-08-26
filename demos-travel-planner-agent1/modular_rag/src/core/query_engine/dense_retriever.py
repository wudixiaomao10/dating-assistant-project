"""Dense Retriever for semantic search using vector embeddings.

此模块实现了 DenseRetriever 组件，它通过向量嵌入（embedding）执行语义检索，
将查询转为向量并从向量存储中检索相似的分片（chunk）。
这是混合检索引擎中的 Dense 路由实现部分。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from src.core.types import RetrievalResult

if TYPE_CHECKING:
    from src.core.settings import Settings
    from src.libs.embedding.base_embedding import BaseEmbedding
    from src.libs.vector_store.base_vector_store import BaseVectorStore

logger = logging.getLogger(__name__)


class DenseRetriever:
    """基于 embedding（向量嵌入）的语义检索器。

    此类通过以下步骤实现语义检索：
    1. 使用配置的 embedding 客户端对查询进行向量化
    2. 调用向量存储进行相似向量检索
    3. 返回标准化的 RetrievalResult 结果对象

    设计原则：
    - 可插拔：embedding_client 和 vector_store 支持依赖注入
    - 配置驱动：默认 top_k 从 settings.retrieval.dense_top_k 获取
    - 可观测：支持 TraceContext，便于集成观测系统
    - 快速失败：对输入和依赖早期校验，错误信息清晰
    - 类型安全：返回标准的 RetrievalResult 类型对象

    属性:
        embedding_client: 查询向量化的 embedding 提供方
        vector_store: 相似度检索的向量存储
        default_top_k: 默认返回结果数

    示例:
        >>> from src.libs.embedding.embedding_factory import EmbeddingFactory
        >>> from src.libs.vector_store.vector_store_factory import VectorStoreFactory
        >>> 
        >>> settings = Settings.load('config/settings.yaml')
        >>> embedding_client = EmbeddingFactory.create(settings)
        >>> vector_store = VectorStoreFactory.create(settings)
        >>> 
        >>> retriever = DenseRetriever(
        ...     settings=settings,
        ...     embedding_client=embedding_client,
        ...     vector_store=vector_store
        ... )
        >>> results = retriever.retrieve("What is RAG?", top_k=5)
    """
    
    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedding_client: Optional[BaseEmbedding] = None,
        vector_store: Optional[BaseVectorStore] = None,
        default_top_k: int = 10,
    ) -> None:
        """初始化 DenseRetriever，注入依赖。

        参数:
            settings: 应用配置。若提供，则用于读取 default_top_k。
            embedding_client: 查询向量化的 embedding 客户端。
                              真正检索时必须传入。
            vector_store: 用于相似度检索的向量存储实例。
                          真正检索时必须传入。
            default_top_k: 默认返回结果数（默认为 10），
                           可通过 settings.retrieval.dense_top_k 覆盖。

        异常:
            ValueError: 若 embedding_client 或 vector_store 必要时未提供。

        注意:
            可通过注入 mock 进行测试，或注入工厂创建的真实实现用于生产。
        """
        self.embedding_client = embedding_client
        self.vector_store = vector_store
        
        # 若 settings 提供，优先从 settings 读取 dense_top_k，否则使用 default_top_k
        self.default_top_k = default_top_k
        if settings is not None:
            retrieval_config = getattr(settings, 'retrieval', None)
            if retrieval_config is not None:
                self.default_top_k = getattr(
                    retrieval_config, 'dense_top_k', default_top_k
                )
        
        logger.info(
            f"DenseRetriever initialized with default_top_k={self.default_top_k}"
        )
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        trace: Optional[Any] = None,
    ) -> List[RetrievalResult]:
        """检索与 query 语义相似的文本分片。

        参数:
            query: 查询字符串。不能为空。
            top_k: 返回的最多结果数。如果为 None，则用默认 default_top_k。
            filters: 可选元数据过滤（如 {"collection": "api-docs"}）
            trace: 可选 TraceContext，用于链路追踪与观测（保留设计，尚未实现）

        返回:
            RetrievalResult 对象列表。已按相似度降序排列。
            每项包含 chunk_id、score、text 和 metadata。

        异常:
            ValueError: query 为空或非法时抛出。
            RuntimeError: embedding_client 或 vector_store 未配置，或检索失败。

        示例:
            >>> results = retriever.retrieve("How to configure Azure OpenAI?")
            >>> for result in results:
            ...     print(f"[{result.score:.2f}] {result.chunk_id}: {result.text[:50]}...")
        """
        # 校验输入
        self._validate_query(query)
        self._validate_dependencies()
        
        # 若未指定 top_k，使用默认值
        effective_top_k = top_k if top_k is not None else self.default_top_k
        
        logger.debug(f"Retrieving for query='{query[:50]}...', top_k={effective_top_k}")
        
        # 步骤 1：对 query 进行嵌入向量化
        try:
            query_vectors = self.embedding_client.embed([query], trace=trace)
            query_vector = query_vectors[0]
        except Exception as e:
            raise RuntimeError(
                f"Failed to embed query: {e}. "
                "Check embedding client configuration and connectivity."
            ) from e
        
        # 步骤 2：向量存储中检索相似文本
        try:
            raw_results = self.vector_store.query(
                vector=query_vector,
                top_k=effective_top_k,
                filters=filters,
                trace=trace,
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to query vector store: {e}. "
                "Check vector store configuration and data availability."
            ) from e
        
        # 步骤 3：转换为标准 RetrievalResult 对象
        results = self._transform_results(raw_results)
        
        logger.debug(f"Retrieved {len(results)} results for query")
        return results
    
    def _validate_query(self, query: str) -> None:
        """校验 query 合法性（必须为非空字符串）。

        参数:
            query: 待校验的查询字符串。

        异常:
            ValueError: query 为空、空白或非字符串时抛出。
        """
        if not isinstance(query, str):
            raise ValueError(
                f"Query must be a string, got {type(query).__name__}"
            )
        if not query.strip():
            raise ValueError("Query cannot be empty or whitespace-only")
    
    def _validate_dependencies(self) -> None:
        """校验必要依赖实例（embedding_client / vector_store）是否可用。

        异常:
            RuntimeError: 任一依赖缺失时抛出异常。
        """
        if self.embedding_client is None:
            raise RuntimeError(
                "DenseRetriever requires an embedding_client. "
                "Provide one during initialization or via setter."
            )
        if self.vector_store is None:
            raise RuntimeError(
                "DenseRetriever requires a vector_store. "
                "Provide one during initialization or via setter."
            )
    
    def _transform_results(
        self,
        raw_results: List[Dict[str, Any]],
    ) -> List[RetrievalResult]:
        """将底层向量存储返回的原始结果转为 RetrievalResult 对象。

        参数:
            raw_results: 底层 vector store 检索出的原始结果列表。
                         每项通常含 id, score, text, metadata 等字段。

        返回:
            RetrievalResult 对象列表。
        """
        results = []
        for raw in raw_results:
            try:
                result = RetrievalResult(
                    chunk_id=str(raw.get('id', '')),
                    score=float(raw.get('score', 0.0)),
                    text=str(raw.get('text', '')),
                    metadata=raw.get('metadata', {}),
                )
                results.append(result)
            except (ValueError, TypeError) as e:
                logger.warning(
                    f"Failed to transform result {raw.get('id', 'unknown')}: {e}. "
                    "Skipping this result."
                )
                continue
        
        return results


def create_dense_retriever(
    settings: Settings,
    embedding_client: Optional[BaseEmbedding] = None,
    vector_store: Optional[BaseVectorStore] = None,
) -> DenseRetriever:
    """DenseRetriever 工厂方法，可选依赖注入。

    本函数简化了 DenseRetriever 的构建：
    - 若未提供 embedding_client/vector_store，会自动调用工厂方法创建

    参数:
        settings: 应用配置
        embedding_client: 可选，指定 embedding client；未提供时自动创建
        vector_store: 可选，指定 vector store；未提供时自动创建

    返回:
        配置完毕的 DenseRetriever 实例

    示例:
        >>> settings = Settings.load('config/settings.yaml')
        >>> retriever = create_dense_retriever(settings)
    """
    # 延迟 import，避免循环依赖导致的问题
    if embedding_client is None:
        # 如果未传入 embedding_client，则通过工厂方法自动创建
        from src.libs.embedding.embedding_factory import EmbeddingFactory
        embedding_client = EmbeddingFactory.create(settings)
    
    if vector_store is None:
        # 如果未传入 vector_store，则通过工厂方法自动创建
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory
        vector_store = VectorStoreFactory.create(settings)
    
    # 返回已配置好的 DenseRetriever 实例
    return DenseRetriever(
        settings=settings,
        embedding_client=embedding_client,
        vector_store=vector_store,
    )
