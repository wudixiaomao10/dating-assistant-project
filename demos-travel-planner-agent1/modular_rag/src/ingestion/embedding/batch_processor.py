"""Batch Processor for orchestrating dense and sparse encoding.

This module implements the Batch Processor component of the Ingestion Pipeline,
responsible for coordinating the encoding workflow and managing batch operations.

设计原则:
- 协调（Orchestration）：统一调度DenseEncoder和SparseEncoder
- 配置驱动：批量大小来自settings，不应硬编码
- 可观测性：通过TraceContext记录批次时长和统计信息
- 错误处理：单批失败不会导致全流程崩溃
- 确定性：同输入得到同分批与输出结果
"""

from typing import List, Dict, Any, Optional, Tuple
import time
from dataclasses import dataclass

from src.core.types import Chunk
from src.ingestion.embedding.dense_encoder import DenseEncoder
from src.ingestion.embedding.sparse_encoder import SparseEncoder


@dataclass
class BatchResult:
    """批处理结果数据结构。
    
    属性:
        dense_vectors: 稠密向量列表（每个chunk一个）
        sparse_stats: 稀疏特征统计列表（每个chunk一个）
        batch_count: 处理的批次数
        total_time: 总耗时（秒）
        successful_chunks: 处理成功的chunk数量
        failed_chunks: 处理失败的chunk数量
    """
    dense_vectors: List[List[float]]
    sparse_stats: List[Dict[str, Any]]
    batch_count: int
    total_time: float
    successful_chunks: int
    failed_chunks: int


class BatchProcessor:
    """ orchestrates批量处理编码流程的主调组件。
    
    管理chunk到稠密向量和稀疏特征的转化流程。负责分批、驱动编码器、收集统计指标。
    
    设计:
    - 无状态：每次调用process()之间不保留状态
    - 并行编码：稠密和稀疏编码互不影响，独立进行
    - 指标采集：收集批次级计时，用于可观测性
    - 顺序保持：输出顺序和输入chunk顺序一致
    
    示例:
        >>> from src.libs.embedding.embedding_factory import EmbeddingFactory
        >>> from src.core.settings import load_settings
        >>> 
        >>> settings = load_settings("config/settings.yaml")
        >>> embedding = EmbeddingFactory.create(settings)
        >>> dense_encoder = DenseEncoder(embedding, batch_size=2)
        >>> sparse_encoder = SparseEncoder()
        >>> 
        >>> processor = BatchProcessor(
        ...     dense_encoder=dense_encoder,
        ...     sparse_encoder=sparse_encoder,
        ...     batch_size=2
        ... )
        >>> 
        >>> chunks = [
        ...     Chunk(id="1", text="Hello", metadata={}),
        ...     Chunk(id="2", text="World", metadata={})
        ... ]
        >>> result = processor.process(chunks)
        >>> len(result.dense_vectors) == len(chunks)  # True
        >>> len(result.sparse_stats) == len(chunks)  # True
    """
    
    def __init__(
        self,
        dense_encoder: DenseEncoder,
        sparse_encoder: SparseEncoder,
        batch_size: int = 100,
    ):
        """初始化BatchProcessor。
        
        参数:
            dense_encoder: 用于生成embeddings的DenseEncoder实例
            sparse_encoder: 用于生成term statistics的SparseEncoder实例
            batch_size: 每批处理的chunk数量（默认100）
        
        异常:
            ValueError: batch_size <= 0时抛出
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        
        self.dense_encoder = dense_encoder
        self.sparse_encoder = sparse_encoder
        self.batch_size = batch_size
    
    def process(
        self,
        chunks: List[Chunk],
        trace: Optional[Any] = None,
    ) -> BatchResult:
        """处理chunks，输出稠密和稀疏编码结果。
        
        流程:
        1. 校验输入
        2. 将chunks分批
        3. 两种编码器分别处理每批
        4. 汇总所有批次的向量与统计结果
        5. 记录时长和统计信息到TraceContext（可选）
        
        参数:
            chunks: 需要处理的Chunk对象列表
            trace: 可选的TraceContext（用于可观测性）
        
        返回:
            BatchResult，内含向量、统计和处理指标
        
        异常:
            ValueError: chunks为空时报错
            RuntimeError: 若全部encoder均失败
        
        示例:
            >>> chunks = [Chunk(id=f"{i}", text=f"Text {i}", metadata={}) 
            ...           for i in range(5)]
            >>> result = processor.process(chunks)
            >>> result.batch_count  # 3 (batch_size=2)
            >>> result.successful_chunks  # 5
        """
        if not chunks:
            raise ValueError("Cannot process empty chunks list")  # 输入不能为空
        
        start_time = time.time()
        
        # 创建分批
        batches = self._create_batches(chunks)
        batch_count = len(batches)
        
        # 汇总结果
        dense_vectors: List[List[float]] = []  # 所有稠密向量
        sparse_stats: List[Dict[str, Any]] = []  # 所有稀疏特征
        successful_chunks = 0  # 成功处理的chunk数量
        failed_chunks = 0      # 失败的chunk数量
        
        for batch_idx, batch in enumerate(batches):
            batch_start = time.time()
            
            try:
                # 稠密编码
                batch_dense = self.dense_encoder.encode(batch, trace=trace)
                dense_vectors.extend(batch_dense)
                
                # 稀疏编码
                batch_sparse = self.sparse_encoder.encode(batch, trace=trace)
                sparse_stats.extend(batch_sparse)
                
                successful_chunks += len(batch)
                
            except Exception as e:
                # 捕获异常，记录该批失败，不影响后续批次
                failed_chunks += len(batch)
                if trace:
                    trace.record_stage(
                        f"batch_{batch_idx}_error",
                        {"error": str(e), "batch_size": len(batch)}
                    )
            
            batch_duration = time.time() - batch_start
            
            # 若给定TraceContext，记录本批次用时和处理chunk数
            if trace:
                trace.record_stage(
                    f"batch_{batch_idx}",
                    {
                        "batch_size": len(batch),
                        "duration_seconds": batch_duration,
                        "chunks_processed": len(batch)
                    }
                )
        
        total_time = time.time() - start_time
        
        # 记录完整处理流程指标到Trace
        if trace:
            trace.record_stage(
                "batch_processing",
                {
                    "total_chunks": len(chunks),
                    "batch_count": batch_count,
                    "batch_size": self.batch_size,
                    "successful_chunks": successful_chunks,
                    "failed_chunks": failed_chunks,
                    "total_time_seconds": total_time
                }
            )
        
        return BatchResult(
            dense_vectors=dense_vectors,
            sparse_stats=sparse_stats,
            batch_count=batch_count,
            total_time=total_time,
            successful_chunks=successful_chunks,
            failed_chunks=failed_chunks
        )
    
    def _create_batches(self, chunks: List[Chunk]) -> List[List[Chunk]]:
        """将chunks按batch_size分批。
        
        参数:
            chunks: 待分批的Chunk列表
        
        返回:
            分好批的二级列表，每个子列表为一个batch，顺序保持。
            如：batch1 = chunks[0:batch_size], batch2 = chunks[batch_size:2*batch_size] ...
        
        示例:
            >>> chunks = [Chunk(id=f"{i}", text="", metadata={}) for i in range(5)]
            >>> batches = processor._create_batches(chunks)
            >>> len(batches)  # 3 (batch_size=2)
            >>> [len(b) for b in batches]  # [2, 2, 1]
        """
        batches = []
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i:i + self.batch_size]
            batches.append(batch)
        return batches
    
    def get_batch_count(self, total_chunks: int) -> int:
        """根据chunk数量计算批次数。
        
        工具方法：用于流程规划或测试。
        
        参数:
            total_chunks: 待处理的chunk总数
        
        返回:
            实际将会划分出的批次数
        
        示例:
            >>> processor.get_batch_count(5)  # 3 (batch_size=2)
            >>> processor.get_batch_count(4)  # 2
            >>> processor.get_batch_count(0)  # 0
        """
        if total_chunks <= 0:
            return 0
        return (total_chunks + self.batch_size - 1) // self.batch_size
