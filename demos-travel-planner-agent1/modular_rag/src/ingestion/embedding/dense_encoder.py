"""Dense Encoder for generating embeddings from text chunks.

This module implements the Dense Encoder component of the Ingestion Pipeline,
responsible for converting text chunks into dense vector representations using
configurable embedding providers.

设计原则（Design Principles）:
- 配置驱动（Config-Driven）：通过工厂模式从settings获取embedding provider
- 批处理（Batch Processing）：通过批量请求优化API调用
- 可观测性（Observable）：接受TraceContext，为后续观测性集成做准备
- 错误处理（Error Handling）：单个失败不会影响整体批次
- 确定性（Deterministic）：同输入稳产同输出
"""

from typing import List, Optional, Any
from src.core.types import Chunk
from src.libs.embedding.base_embedding import BaseEmbedding


class DenseEncoder:
    """使用BaseEmbedding provider将文本分块编码为稠密向量（dense vector）。
    
    该编码器是摄取（ingestion）流程与可插拔embedding层的桥梁。
    负责分批处理、错误处理，并保持输入分块与输出向量一一对应。
    
    设计点:
    - 依赖注入：接收BaseEmbedding实例（不在此直接调用工厂）
    - 批为单位处理（Batch-First）
    - 无状态（Stateless）：每次encode()调用间无内部状态残留
    
    示例:
        >>> from src.libs.embedding.embedding_factory import EmbeddingFactory
        >>> from src.core.settings import load_settings
        >>> 
        >>> settings = load_settings("config/settings.yaml")
        >>> embedding = EmbeddingFactory.create(settings)
        >>> encoder = DenseEncoder(embedding, batch_size=32)
        >>> 
        >>> chunks = [Chunk(id="1", text="Hello world", metadata={})]
        >>> vectors = encoder.encode(chunks)
        >>> print(len(vectors))  # 1
        >>> print(len(vectors[0]))  # 向量维度（如1536）
    """
    
    def __init__(
        self,
        embedding: BaseEmbedding,
        batch_size: int = 100,
    ):
        """初始化DenseEncoder。
        
        参数:
            embedding: Embedding provider的实例（由EmbeddingFactory提供）
            batch_size: 每次API调用处理的chunk数（默认100）
        
        异常:
            ValueError: 若batch_size <= 0
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        
        self.embedding = embedding
        self.batch_size = batch_size
    
    def encode(
        self,
        chunks: List[Chunk],
        trace: Optional[Any] = None,
    ) -> List[List[float]]:
        """将chunk编码为稠密向量
        
        步骤:
        1. 提取每个chunk中的文本
        2. 根据batch_size做分批
        3. 调用embedding.embed()处理每一批
        4. 拼接结果，并保证顺序不变
        
        参数:
            chunks: 需要编码的Chunk对象列表
            trace: 可选TraceContext，用于观测性（预留给未来扩展）
        
        返回:
            向量列表（顺序与chunks一致）。每个向量是一组float，维度由embedding模型决定。
        
        异常:
            ValueError: 若chunks为空
            RuntimeError: 若embedding provider所有批均失败
        
        示例:
            >>> chunks = [
            ...     Chunk(id="1", text="First chunk", metadata={}),
            ...     Chunk(id="2", text="Second chunk", metadata={})
            ... ]
            >>> vectors = encoder.encode(chunks)
            >>> len(vectors) == len(chunks)  # True
        """
        if not chunks:
            raise ValueError("Cannot encode empty chunks list")  # 不能编码空的chunks列表
        
        # 提取所有chunk中的text文本
        texts = [chunk.text for chunk in chunks]
        
        # 校验: 所有文本必须非空
        for i, text in enumerate(texts):
            if not text or not text.strip():
                raise ValueError(
                    f"Chunk at index {i} (id={chunks[i].id}) has empty or whitespace-only text"
                )
        
        # 按批次处理
        all_vectors: List[List[float]] = []
        
        for batch_start in range(0, len(texts), self.batch_size):
            batch_end = min(batch_start + self.batch_size, len(texts))
            batch_texts = texts[batch_start:batch_end]
            
            try:
                # 调用embedding provider，批量返回向量
                batch_vectors = self.embedding.embed(
                    texts=batch_texts,
                    trace=trace,
                )
                
                # 校验返回的向量数和输入文本数一致
                if len(batch_vectors) != len(batch_texts):
                    raise RuntimeError(
                        f"Embedding provider returned {len(batch_vectors)} vectors "
                        f"for {len(batch_texts)} texts in batch {batch_start}-{batch_end}"
                    )
                
                all_vectors.extend(batch_vectors)
                
            except Exception as e:
                # 抛出详细批次失败信息
                raise RuntimeError(
                    f"Failed to encode batch {batch_start}-{batch_end}: {str(e)}"
                ) from e
        
        # 总体校验: 最终向量数必须和chunk数一致
        if len(all_vectors) != len(chunks):
            raise RuntimeError(
                f"Vector count mismatch: got {len(all_vectors)} vectors "
                f"for {len(chunks)} chunks"
            )
        
        # 校验向量维度完全一致
        if all_vectors:
            expected_dim = len(all_vectors[0])
            for i, vec in enumerate(all_vectors):
                if len(vec) != expected_dim:
                    raise RuntimeError(
                        f"Inconsistent vector dimensions: vector {i} has "
                        f"{len(vec)} dimensions, expected {expected_dim}"
                    )
        
        return all_vectors
    
    def get_batch_count(self, num_chunks: int) -> int:
        """计算给定chunk数量需分多少批
        
        通用工具方法，用于日志/进度条/监控等场景
        
        参数:
            num_chunks: 分块数
        
        返回:
            所需批次数
        """
        if num_chunks <= 0:
            return 0
        return (num_chunks + self.batch_size - 1) // self.batch_size
