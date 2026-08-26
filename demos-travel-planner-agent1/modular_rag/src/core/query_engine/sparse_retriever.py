"""稀疏检索器：基于BM25关键词检索（支持Hybrid检索的稀疏通道）。

本模块实现了SparseRetriever组件，执行基于BM25倒排索引的关键词检索。
它构成了Hybrid检索引擎中的稀疏内容路由，与DenseRetriever的语义检索互补。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from src.core.types import RetrievalResult

if TYPE_CHECKING:
    from src.core.settings import Settings
    from src.ingestion.storage.bm25_indexer import BM25Indexer
    from src.libs.vector_store.base_vector_store import BaseVectorStore

logger = logging.getLogger(__name__)


class SparseRetriever:
    """基于BM25关键词检索的稀疏检索器。

    该类通过以下步骤执行基于关键词的检索：
    1. 用关键词在BM25索引中查询，获取匹配的chunk_id及分数
    2. 通过vector store的get_by_ids()方法获取文本及元数据
    3. 返回标准化的RetrievalResult对象

    设计原则：
    - 可插拔：接收bm25_indexer和vector_store，支持依赖注入
    - 配置驱动：默认top_k和collection可从settings读取
    - 可观测：可选接收TraceContext参数以便集成观察性工具
    - 快速失败：早期校验输入，错误提前抛出
    - 类型安全：返回与DenseRetriever相同的标准化RetrievalResult对象

    属性（Attributes）:
        bm25_indexer: 用于关键词检索的BM25索引器
        vector_store: 用于获取文本和元数据的向量存储
        default_top_k: 默认返回的结果数
        default_collection: 默认检索的BM25索引集合名

    示例（Example）:
        >>> from src.ingestion.storage.bm25_indexer import BM25Indexer
        >>> from src.libs.vector_store.vector_store_factory import VectorStoreFactory
        >>> 
        >>> settings = Settings.load('config/settings.yaml')
        >>> bm25_indexer = BM25Indexer(index_dir="data/db/bm25")
        >>> bm25_indexer.load("default")
        >>> vector_store = VectorStoreFactory.create(settings)
        >>> 
        >>> retriever = SparseRetriever(
        ...     settings=settings,
        ...     bm25_indexer=bm25_indexer,
        ...     vector_store=vector_store
        ... )
        >>> results = retriever.retrieve(["RAG", "retrieval"], top_k=5)
    """
    
    def __init__(
        self,
        settings: Optional[Settings] = None,
        bm25_indexer: Optional[BM25Indexer] = None,
        vector_store: Optional[BaseVectorStore] = None,
        default_top_k: int = 10,
        default_collection: str = "default",
    ) -> None:
        """
        初始化稀疏检索器并注入依赖。

        参数说明（Args）:
            settings: 应用配置，若未指定default_top_k时用于读取默认top_k
            bm25_indexer: BM25关键词检索器，实际检索所必需
            vector_store: 用于获取文本和元数据的向量存储器，实际检索所必需
            default_top_k: 默认召回结果数（默认10，可被settings覆盖）
            default_collection: 默认BM25索引集合名（默认"default"）

        说明（Note）:
            可用于测试（注入mock）或生产（工厂生成真实依赖）
        """
        self.bm25_indexer = bm25_indexer
        self.vector_store = vector_store
        self.default_collection = default_collection
        
        # 从settings中提取default_top_k（如果有）
        self.default_top_k = default_top_k
        if settings is not None:
            retrieval_config = getattr(settings, 'retrieval', None)
            if retrieval_config is not None:
                self.default_top_k = getattr(
                    retrieval_config, 'sparse_top_k', default_top_k
                )
        
        logger.info(
            f"SparseRetriever initialized with default_top_k={self.default_top_k}, "
            f"default_collection='{self.default_collection}'"
        )
    
    def retrieve(
        self,
        keywords: List[str],
        top_k: Optional[int] = None,
        collection: Optional[str] = None,
        trace: Optional[Any] = None,
    ) -> List[RetrievalResult]:
        """
        使用BM25检索与关键词匹配的内容块。

        参数说明（Args）:
            keywords: 需检索的关键词列表（如经过QueryProcessor处理后）
            top_k: 返回结果上限。如为None则使用default_top_k
            collection: BM25索引集合名称。如为None则用default_collection
            trace: 可选，观察性上下文对象

        返回值（Returns）:
            RetrievalResult对象列表，按BM25分数降序排列。每条包含chunk_id, score, text和metadata

        抛出异常（Raises）:
            ValueError: 关键词为空
            RuntimeError: bm25_indexer或vector_store未配置，或检索失败

        示例（Example）:
            >>> results = retriever.retrieve(["Azure", "OpenAI", "配置"])
            >>> for result in results:
            ...     print(f"[{result.score:.2f}] {result.chunk_id}: {result.text[:50]}...")
        """
        # 校验输入关键词及依赖
        self._validate_keywords(keywords)
        self._validate_dependencies()
        
        # 优先使用实参，否则取配置默认
        effective_top_k = top_k if top_k is not None else self.default_top_k
        effective_collection = collection if collection is not None else self.default_collection
        
        logger.debug(
            f"Retrieving for keywords={keywords[:5]}{'...' if len(keywords) > 5 else ''}, "
            f"top_k={effective_top_k}, collection='{effective_collection}'"
        )
        
        # 步骤1：确保BM25索引已加载
        if not self._ensure_index_loaded(effective_collection):
            logger.warning(
                f"BM25 index for collection '{effective_collection}' not available. "
                "Returning empty results."
            )
            return []
        
        # 步骤2：查询BM25索引
        try:
            bm25_results = self.bm25_indexer.query(
                query_terms=keywords,
                top_k=effective_top_k,
                trace=trace,
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to query BM25 index: {e}. "
                "Check index availability and query terms."
            ) from e
        
        # 无匹配则提前返回
        if not bm25_results:
            logger.debug("BM25 query returned no results")
            return []
        
        # 步骤3：用chunk_id去向量库批量取原文及元数据
        chunk_ids = [r["chunk_id"] for r in bm25_results]
        try:
            records = self.vector_store.get_by_ids(chunk_ids, trace=trace)
        except Exception as e:
            raise RuntimeError(
                f"Failed to fetch records from vector store: {e}. "
                "Check vector store configuration and data availability."
            ) from e
        
        # 步骤4：合并BM25分数与文档内容
        results = self._merge_results(bm25_results, records)
        
        logger.debug(f"Retrieved {len(results)} results for keywords")
        return results
    
    def _validate_keywords(self, keywords: List[str]) -> None:
        """
        校验关键词列表。

        参数说明（Args）:
            keywords: 待校验的关键词列表

        抛出异常（Raises）:
            ValueError: 如果keywords为空或不是list
        """
        if not isinstance(keywords, list):
            raise ValueError(
                f"Keywords must be a list, got {type(keywords).__name__}"
            )
        if not keywords:
            raise ValueError("Keywords list cannot be empty")
        # 允许空字符串存在（只是不会命中任何内容）
    
    def _validate_dependencies(self) -> None:
        """
        校验依赖项配置是否齐全。

        抛出异常（Raises）:
            RuntimeError: 若bm25_indexer或vector_store未配置
        """
        if self.bm25_indexer is None:
            raise RuntimeError(
                "SparseRetriever requires a bm25_indexer. "
                "Provide one during initialization or via setter."
            )
        if self.vector_store is None:
            raise RuntimeError(
                "SparseRetriever requires a vector_store. "
                "Provide one during initialization or via setter."
            )
    
    def _ensure_index_loaded(self, collection: str) -> bool:
        """
        确保指定集合的BM25索引已加载（每次都从磁盘恢复，以适应多进程更新）。

        参数说明（Args）:
            collection: 要加载的集合名

        返回值（Returns）:
            成功加载返回True，否则False
        """
        try:
            loaded = self.bm25_indexer.load(collection=collection)
            return loaded
        except Exception as e:
            logger.warning(f"Failed to load BM25 index for collection '{collection}': {e}")
            return False
    
    def _merge_results(
        self,
        bm25_results: List[Dict[str, Any]],
        records: List[Dict[str, Any]],
    ) -> List[RetrievalResult]:
        """
        将BM25检索结果（分数）与向量库中取出的文本和元数据进行合并。

        参数说明（Args）:
            bm25_results: BM25结果，每条包含'chunk_id'和'score'
            records: 向量库返回的文档，每条包含'id', 'text', 'metadata'

        返回值（Returns）:
            补全信息后的RetrievalResult对象列表
        """
        results = []
        
        for bm25_result, record in zip(bm25_results, records):
            chunk_id = bm25_result["chunk_id"]
            score = bm25_result["score"]
            
            # 处理未命中文档的情况
            if not record:
                logger.warning(
                    f"No record found in vector store for chunk_id='{chunk_id}'. "
                    "Skipping this result."
                )
                continue
            
            # 校验记录字段
            text = record.get('text', '')
            metadata = record.get('metadata', {})
            
            try:
                result = RetrievalResult(
                    chunk_id=chunk_id,
                    score=float(score),
                    text=str(text),
                    metadata=metadata,
                )
                results.append(result)
            except (ValueError, TypeError) as e:
                logger.warning(
                    f"Failed to create RetrievalResult for chunk_id='{chunk_id}': {e}. "
                    "Skipping this result."
                )
                continue
        
        return results


def create_sparse_retriever(
    settings: Settings,
    bm25_indexer: Optional[BM25Indexer] = None,
    vector_store: Optional[BaseVectorStore] = None,
    index_dir: str = "data/db/bm25",
) -> SparseRetriever:
    """
    工厂函数：创建一个可注入依赖的SparseRetriever实例

    本函数简化了SparseRetriever的创建：
    若未指定bm25_indexer或vector_store，则自动按工厂模式构造。

    参数说明（Args）:
        settings: 应用配置
        bm25_indexer: 可选，预配置的BM25索引器，未指定时默认创建
        vector_store: 可选，预配置的向量存储，未指定时自动构建
        index_dir: BM25索引文件目录，默认"data/db/bm25"

    返回值（Returns）:
        已配置好的SparseRetriever实例

    示例（Example）:
        >>> settings = Settings.load('config/settings.yaml')
        >>> retriever = create_sparse_retriever(settings)
    """
    # 懒加载，避免循环依赖
    if bm25_indexer is None:
        from src.ingestion.storage.bm25_indexer import BM25Indexer
        bm25_indexer = BM25Indexer(index_dir=index_dir)
    
    if vector_store is None:
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory
        vector_store = VectorStoreFactory.create(settings)
    
    return SparseRetriever(
        settings=settings,
        bm25_indexer=bm25_indexer,
        vector_store=vector_store,
    )
