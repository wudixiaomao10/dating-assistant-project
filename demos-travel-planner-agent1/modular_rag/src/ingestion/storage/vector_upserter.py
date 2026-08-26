"""Vector Upserter（向量写入器）：用于将分块（chunk）写入向量数据库。

本模块实现了VectorUpserter组件，主要负责：
- 从内容生成确定性的chunk ID
- 将chunk和向量转换为存储记录
- 调用VectorStore，实现幂等写入
- 支持分批批量操作且保持顺序一致

设计原则：
- 幂等性：相同内容产出相同ID，可安全重复写入
- 可观测性：支持TraceContext，便于未来集成可观测性
- 配置驱动：使用settings中的VectorStoreFactory
- 确定性：基于哈希的稳定ID生成
- 类型安全：全量类型标注与校验
"""

import hashlib
from typing import List, Dict, Any, Optional

from src.core.types import Chunk
from src.core.settings import Settings
from src.libs.vector_store.vector_store_factory import VectorStoreFactory


class VectorUpserter:
    """将chunk与向量幂等写入向量数据库的组件。
    
    该组件接收来自DenseEncoder的chunk及其稠密向量，
    生成稳定的chunk ID，并写入到配置指定的向量存储。

    Chunk ID 格式：
        {source_path_hash}_{chunk_index:04d}_{content_hash}
    
    其中：
    - source_path_hash：SHA256(source_path)取前8位
    - chunk_index：0补满4位
    - content_hash：SHA256(chunk.text)取前8位
    
    这样能保证：
    - 内容相同→ID相同（幂等性保证）
    - 内容变动→ID变化（支持版本变更）
    - ID可读可追溯源头

    示例:
        >>> upserter = VectorUpserter(settings)
        >>> 
        >>> chunks = [
        ...     Chunk(id="temp1", text="Hello world", metadata={"source_path": "doc.pdf", "chunk_index": 0}),
        ...     Chunk(id="temp2", text="Python rocks", metadata={"source_path": "doc.pdf", "chunk_index": 1})
        ... ]
        >>> vectors = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        >>> 
        >>> upserter.upsert(chunks, vectors)
        >>> # 实际写入的chunk ID如: "a1b2c3d4_0000_e5f6g7h8"
    """
    
    def __init__(self, settings: Settings, collection_name: Optional[str] = None):
        """初始化VectorUpserter，构造指定的向量存储对象。
        
        参数:
            settings: 应用配置，包含向量存储设置
            collection_name: 可选参数，覆盖settings中的默认集合名
        
        异常:
            ValueError: 如果配置不合法或向量存储创建失败
        """
        self.settings = settings
        kwargs = {}
        if collection_name:
            kwargs['collection_name'] = collection_name
        self.vector_store = VectorStoreFactory.create(settings, **kwargs)
    
    def upsert(
        self,
        chunks: List[Chunk],
        vectors: List[List[float]],
        trace: Optional[Any] = None,
    ) -> List[str]:
        """将chunks及其对应向量幂等写入向量存储。
        
        参数:
            chunks: 待存储的Chunk对象列表
            vectors: 每个chunk对应的embedding向量列表（长度、顺序一致）
            trace: 可选的TraceContext（用于观测性扩展，预留）
        
        返回:
            实际写入的chunk ID列表（顺序同输入）
        
        异常:
            ValueError: 输入chunks和vectors数量不一致，或缺必需元数据
            RuntimeError: 向量存储upsert操作失败
        
        示例:
            >>> chunks = [Chunk(...), Chunk(...)]
            >>> vectors = [[0.1, 0.2], [0.3, 0.4]]
            >>> chunk_ids = upserter.upsert(chunks, vectors)
            >>> len(chunk_ids) == len(chunks)  # True
        """
        # 校验输入长度必须一致
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Chunk count ({len(chunks)}) must match vector count ({len(vectors)})"
            )
        
        if not chunks:
            raise ValueError("Cannot upsert empty chunks list")
        
        # 生成稳定ID并构造存储记录
        records = []
        chunk_ids = []
        
        for chunk, vector in zip(chunks, vectors):
            # 生成确定性的chunk ID
            chunk_id = self._generate_chunk_id(chunk)
            chunk_ids.append(chunk_id)
            
            # 构造向量存储记录
            record = {
                "id": chunk_id,
                "vector": vector,
                "metadata": {
                    **chunk.metadata,        # 保留全部原始元数据
                    "text": chunk.text,     # 存全文便于检索
                    "chunk_id": chunk_id,   # 冗余一份chunk_id用于查询
                },
            }
            records.append(record)
        
        # 执行幂等写入
        try:
            self.vector_store.upsert(records, trace=trace)
        except Exception as e:
            raise RuntimeError(
                f"Vector store upsert failed: {str(e)}"
            ) from e
        
        return chunk_ids
    
    def _generate_chunk_id(self, chunk: Chunk) -> str:
        """根据内容生成确定性chunk ID。
        
        参数:
            chunk: 需要生成ID的Chunk对象
        
        返回:
            稳定的chunk ID字符串
        
        异常:
            ValueError: 缺失必要的元数据字段
        """
        # 校验必须的元数据
        if "source_path" not in chunk.metadata:
            raise ValueError("Chunk metadata must contain 'source_path'")
        if "chunk_index" not in chunk.metadata:
            raise ValueError("Chunk metadata must contain 'chunk_index'")
        
        source_path = chunk.metadata["source_path"]
        chunk_index = chunk.metadata["chunk_index"]
        
        # 计算稳定哈希
        source_hash = hashlib.sha256(source_path.encode("utf-8")).hexdigest()[:8]
        content_hash = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()[:8]
        
        # 格式: {source_hash}_{index:04d}_{content_hash}
        chunk_id = f"{source_hash}_{chunk_index:04d}_{content_hash}"
        
        return chunk_id
    
    def upsert_batch(
        self,
        batches: List[tuple[List[Chunk], List[List[float]]]],
        trace: Optional[Any] = None,
    ) -> List[str]:
        """支持批量（多批）chunks和向量的批量写入。
        
        该接口便于接收BatchProcessor的批处理输出，将所有批次展平后一次写入，
        以保持顺序、减少向量存储交互次数。
        
        参数:
            batches: [(chunks, vectors)]形式的批处理输出
            trace: 可选的TraceContext
        
        返回:
            所有生成的chunk ID（按顺序拼接）

        示例:
            >>> batch1 = ([chunk1, chunk2], [[0.1, 0.2], [0.3, 0.4]])
            >>> batch2 = ([chunk3], [[0.5, 0.6]])
            >>> chunk_ids = upserter.upsert_batch([batch1, batch2])
            >>> len(chunk_ids)  # 3
        """
        # 展平所有批次
        all_chunks = []
        all_vectors = []
        
        for chunks, vectors in batches:
            all_chunks.extend(chunks)
            all_vectors.extend(vectors)
        
        # 统一执行一次upsert
        return self.upsert(all_chunks, all_vectors, trace=trace)
