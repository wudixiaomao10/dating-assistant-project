"""Reciprocal Rank Fusion (RRF) for combining multiple retrieval results.

该模块实现了RRF融合算法，将来自稠密（Dense）和稀疏（Sparse）检索器的排序列表合并成统一排序。
RRF是一种简单而有效的排序融合方法，无需分数归一化。

参考文献:
    Cormack, G. V., Clarke, C. L., & Buettcher, S. (2009).
    "Reciprocal rank fusion outperforms condorcet and individual rank learning methods."
    SIGIR '09.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from src.core.types import RetrievalResult

logger = logging.getLogger(__name__)


class RRFFusion:
    """Reciprocal Rank Fusion (RRF) 用于合并多个检索排序列表。
    
    RRF通过下列公式融合多个数据源的排序结果:
        RRF_score(d) = Σ 1 / (k + rank(d))
    
    其中:
        - d：文档(chunk)
        - k：平滑常数（通常为60）
        - rank(d)：文档d在一个排序列表中的1-based排名

    主要特性:
    - 决定性: 相同输入总是产生相同输出顺序
    - 与分数无关: 只用排序位置，不用原始分数
    - 无需归一化: 可处理不同量纲的分数
    - 支持缺省: 仅在单一结果中的文档同样可以被融合

    设计原则:
    - 可配置：k参数可调（默认60）
    - 类型安全：返回标准化的RetrievalResult对象
    - 稳定排序：并以chunk_id做平行分数情况下的二次排序
    - 可观测：全程日志便于调试融合过程

    属性:
        k: RRF公式中的平滑常数（默认60），越大则较低排名文档的分数权重降低。

    示例:
        >>> fusion = RRFFusion(k=60)
        >>> dense_results = [
        ...     RetrievalResult(chunk_id="a", score=0.9, text="...", metadata={}),
        ...     RetrievalResult(chunk_id="b", score=0.8, text="...", metadata={}),
        ... ]
        >>> sparse_results = [
        ...     RetrievalResult(chunk_id="b", score=5.2, text="...", metadata={}),
        ...     RetrievalResult(chunk_id="c", score=4.1, text="...", metadata={}),
        ... ]
        >>> fused = fusion.fuse([dense_results, sparse_results], top_k=5)
    """
    
    # RRF公式推荐的默认平滑常数
    DEFAULT_K = 60
    
    def __init__(self, k: int = DEFAULT_K) -> None:
        """初始化RRF融合对象，支持k平滑常数的可配置。
        
        参数:
            k: RRF公式平滑常数（默认60）。
               - 必须为正整数
               - k越大，排名差距影响越小
               - 常用：60（原论文），20，100
        
        抛出:
            ValueError: 若k不是正整数。
        """
        if not isinstance(k, int) or k <= 0:
            raise ValueError(f"k must be a positive integer, got {k}")
        
        self.k = k
        logger.info(f"RRFFusion initialized with k={k}")  # 初始化信息日志
    
    def fuse(
        self,
        ranking_lists: List[List[RetrievalResult]],
        top_k: Optional[int] = None,
        trace: Optional[Any] = None,
    ) -> List[RetrievalResult]:
        """对多个排序列表使用RRF进行融合。
        
        参数:
            ranking_lists: 若干排序列表，每个元素为按相关性递减排序的RetrievalResult。
                           通常如[dense_results, sparse_results]。
            top_k: 限定返回结果数量，None为不限定。
            trace: 预留跟踪参数（如Stage F阶段）。
        
        返回:
            根据融合RRF分数排序后的RetrievalResult列表，
            其中score字段为RRF分数，不是原检索分数。
            文本及元数据以首次出现的为准。

        抛出:
            ValueError: 若ranking_lists为空。

        说明:
            - 多个列表同时出现的文档分数会累计
            - 仅出现于一个列表的文档也有RRF分数
            - 分数相同时，按chunk_id保证排序稳定

        示例:
            >>> fusion = RRFFusion(k=60)
            >>> fused = fusion.fuse([dense_results, sparse_results], top_k=10)
            >>> for r in fused:
            ...     print(f"[RRF={r.score:.4f}] {r.chunk_id}")
        """
        if not ranking_lists:
            raise ValueError("ranking_lists cannot be empty")
        
        # 过滤掉空列表
        non_empty_lists = [lst for lst in ranking_lists if lst]
        
        if not non_empty_lists:
            logger.debug("All ranking lists are empty, returning empty result")
            return []
        
        logger.debug(
            f"Fusing {len(non_empty_lists)} ranking lists with "
            f"sizes {[len(lst) for lst in non_empty_lists]}"
        )
        
        # 步骤1：对每个唯一chunk计算RRF分数
        rrf_scores: Dict[str, float] = {}        # 每个chunk_id累加RRF分数
        chunk_data: Dict[str, RetrievalResult] = {}  # 保存首次出现的文本和元数据信息
        
        for list_idx, ranking_list in enumerate(non_empty_lists):
            for rank, result in enumerate(ranking_list, start=1):
                chunk_id = result.chunk_id
                
                # RRF分数单项贡献: 1 / (k + rank)
                rrf_contribution = 1.0 / (self.k + rank)
                
                # 第一次出现则保存相关数据
                if chunk_id not in rrf_scores:
                    rrf_scores[chunk_id] = 0.0
                    chunk_data[chunk_id] = result  # 首次数据用于生成最终对象
                
                # 分数叠加
                rrf_scores[chunk_id] += rrf_contribution
        
        logger.debug(f"Computed RRF scores for {len(rrf_scores)} unique chunks")
        
        # 步骤2：根据RRF分数构造融合结果对象
        fused_results = []
        for chunk_id, rrf_score in rrf_scores.items():
            original = chunk_data[chunk_id]
            fused_results.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    score=rrf_score,
                    text=original.text,
                    metadata=original.metadata.copy(),
                )
            )
        
        # 步骤3：按RRF分数降序（同时chunk_id字典序升序）排序
        fused_results.sort(key=lambda r: (-r.score, r.chunk_id))
        
        # 步骤4：如果指定top_k，则裁剪
        if top_k is not None and top_k > 0:
            fused_results = fused_results[:top_k]
        
        logger.debug(
            f"Fusion complete: {len(fused_results)} results "
            f"(top_k={top_k if top_k else 'all'})"
        )
        
        return fused_results
    
    def fuse_with_weights(
        self,
        ranking_lists: List[List[RetrievalResult]],
        weights: Optional[List[float]] = None,
        top_k: Optional[int] = None,
        trace: Optional[Any] = None,
    ) -> List[RetrievalResult]:
        """融合多个排序列表，并可对每个列表指定权重。
        
        该方法是fuse()的扩展，允许针对不同来源赋予不同权重。
        例如，可以为语义检索的Dense结果赋予更高权重，为关键词检索的Sparse结果赋更高权重。

        参数:
            ranking_lists: 若干检索排序列表，每项为RetrievalResult。
            weights: 每个排序列表的权重（默认均为1.0），长度须与ranking_lists一致。
            top_k: 限定返回结果数量，None为不限定。
            trace: 预留TraceContext参数。

        返回:
            基于权重融合后的RetrievalResult列表，按加权RRF分数降序排序。

        抛出:
            ValueError: 若ranking_lists为空，或权重参数与排序列表数量不一致。

        示例:
            >>> fusion = RRFFusion(k=60)
            >>> # 为dense_results赋予1.5倍权重
            >>> fused = fusion.fuse_with_weights(
            ...     [dense_results, sparse_results],
            ...     weights=[1.5, 1.0],
            ...     top_k=10
            ... )
        """
        if not ranking_lists:
            raise ValueError("ranking_lists cannot be empty")
        
        # 默认均分权重
        if weights is None:
            weights = [1.0] * len(ranking_lists)
        
        if len(weights) != len(ranking_lists):
            raise ValueError(
                f"weights length ({len(weights)}) must match "
                f"ranking_lists length ({len(ranking_lists)})"
            )
        
        # 权重有效性检查
        for i, w in enumerate(weights):
            if not isinstance(w, (int, float)) or w < 0:
                raise ValueError(f"Weight at index {i} must be non-negative, got {w}")
        
        # 过滤掉空列表，同时权重同步过滤
        filtered = [
            (lst, w) for lst, w in zip(ranking_lists, weights) if lst
        ]
        
        if not filtered:
            logger.debug("All ranking lists are empty, returning empty result")
            return []
        
        non_empty_lists, filtered_weights = zip(*filtered)
        
        logger.debug(
            f"Fusing {len(non_empty_lists)} ranking lists with "
            f"weights={list(filtered_weights)}"
        )
        
        # 加权RRF分数融合
        rrf_scores: Dict[str, float] = {}
        chunk_data: Dict[str, RetrievalResult] = {}
        
        for list_idx, (ranking_list, weight) in enumerate(zip(non_empty_lists, filtered_weights)):
            for rank, result in enumerate(ranking_list, start=1):
                chunk_id = result.chunk_id
                
                # 加权RRF贡献
                rrf_contribution = weight * (1.0 / (self.k + rank))
                
                if chunk_id not in rrf_scores:
                    rrf_scores[chunk_id] = 0.0
                    chunk_data[chunk_id] = result
                
                rrf_scores[chunk_id] += rrf_contribution
        
        # 构造融合检索结果并排序
        fused_results = [
            RetrievalResult(
                chunk_id=chunk_id,
                score=rrf_score,
                text=chunk_data[chunk_id].text,
                metadata=chunk_data[chunk_id].metadata.copy(),
            )
            for chunk_id, rrf_score in rrf_scores.items()
        ]
        
        fused_results.sort(key=lambda r: (-r.score, r.chunk_id))
        
        if top_k is not None and top_k > 0:
            fused_results = fused_results[:top_k]
        
        return fused_results


def rrf_score(rank: int, k: int = RRFFusion.DEFAULT_K) -> float:
    """计算单个排名项的RRF分数贡献。
    
    这是一个用于计算单项RRF贡献值的工具函数。
    
    参数:
        rank: 1-based排名(1为最优)
        k: 平滑常数（默认60）
    
    返回:
        RRF贡献分数: 1 / (k + rank)
    
    抛出:
        ValueError: 若rank或k不是正整数。

    示例:
        >>> rrf_score(1, k=60)  # 第一名
        0.01639344262295082
        >>> rrf_score(10, k=60) # 第十名
        0.014285714285714285
    """
    if not isinstance(rank, int) or rank <= 0:
        raise ValueError(f"rank must be a positive integer, got {rank}")
    if not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")
    
    return 1.0 / (k + rank)
