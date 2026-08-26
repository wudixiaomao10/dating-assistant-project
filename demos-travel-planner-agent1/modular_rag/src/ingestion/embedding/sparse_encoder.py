"""Sparse Encoder for generating BM25 term statistics from text chunks.

该模块实现了稀疏编码器（Sparse Encoder）组件，用于从文本块中提取BM25索引所需的词项（term）统计信息。

设计原则:
- 无状态处理: encode() 调用之间不保留内部状态
- 可观测性: 接受 TraceContext，便于未来集成观测功能
- 确定性: 相同输入始终产出相同统计结果
- 明确契约: 为下游 BM25Indexer 提供清晰输出结构
"""

from typing import List, Dict, Optional, Any
from collections import Counter
import re

import jieba

from src.core.types import Chunk


class SparseEncoder:
    """将文本块编码为BM25词项统计信息的编码器。
    
    该编码器主要为BM25索引准备每个文本块的词项统计信息。
    实际的索引构建在BM25Indexer（C12）中进行。
    
    输出结构:
        为每个chunk输出如下格式的统计数据:
        {
            "chunk_id": str,                              # chunk的ID
            "term_frequencies": Dict[str, int],           # 词项及其在该chunk中的出现次数
            "doc_length": int,                            # chunk中的总词元数量
            "unique_terms": int                           # chunk中的不同词元数（词汇表大小）
        }
    
    设计说明:
    - 分词: 默认使用空格分词及小写化（后期可增强）
    - 停用词: 默认无（后续可添加）
    - 确定性: 相同文本块始终输出相同统计结果
    
    示例:
        >>> from src.core.types import Chunk
        >>> encoder = SparseEncoder()
        >>> 
        >>> chunks = [Chunk(id="1", text="Hello world hello", metadata={})]
        >>> stats = encoder.encode(chunks)
        >>> stats[0]["term_frequencies"]["hello"]  # 2
        >>> stats[0]["doc_length"]  # 3
    """
    
    def __init__(
        self,
        min_term_length: int = 2,
        lowercase: bool = True,
    ):
        """初始化SparseEncoder。
        
        参数:
            min_term_length: 词元最小长度（字符）（默认: 2）
            lowercase: 是否转为小写（默认: True）
        
        异常:
            ValueError: 如果 min_term_length < 1
        """
        if min_term_length < 1:
            raise ValueError(f"min_term_length must be >= 1, got {min_term_length}")
        
        self.min_term_length = min_term_length
        self.lowercase = lowercase
    
    def encode(
        self,
        chunks: List[Chunk],
        trace: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """将文本块列表编码为BM25词项统计信息。
        
        对每个chunk，提取:
        - 词项频率（词元->出现次数）
        - 文档长度（词元总数）
        - 不重复词元数
        
        参数:
            chunks: 待编码的Chunk对象列表
            trace: 可选的TraceContext（用于未来观测功能，保留参数）
        
        返回:
            Stats字典组成的列表（与chunks顺序一致）。
            每个字典包含: chunk_id, term_frequencies, doc_length, unique_terms
        
        异常:
            ValueError: 如果chunks为空列表
            ValueError: 如果任一chunk的文本为空
        
        示例:
            >>> chunks = [
            ...     Chunk(id="1", text="machine learning", metadata={}),
            ...     Chunk(id="2", text="deep learning networks", metadata={})
            ... ]
            >>> stats = encoder.encode(chunks)
            >>> len(stats) == len(chunks)  # True
            >>> stats[0]["term_frequencies"]["machine"]  # 1
            >>> stats[1]["doc_length"]  # 3
        """
        if not chunks:
            raise ValueError("Cannot encode empty chunks list")  # 不能为空列表
        
        results = []
        
        for i, chunk in enumerate(chunks):
            # 校验chunk文本内容
            if not chunk.text or not chunk.text.strip():
                raise ValueError(
                    f"Chunk at index {i} (id={chunk.id}) has empty or whitespace-only text"  # 内容不能为空或纯空白
                )
            
            # 分词并统计词项
            terms = self._tokenize(chunk.text)
            term_frequencies = Counter(terms)
            
            # 构建统计字典
            stat_dict = {
                "chunk_id": chunk.id,
                "term_frequencies": dict(term_frequencies),  # Counter转为dict
                "doc_length": len(terms),
                "unique_terms": len(term_frequencies),
            }
            
            results.append(stat_dict)
        
        return results
    
    def _tokenize(self, text: str) -> List[str]:
        """将输入文本分词为词项。
        
        使用jieba对中文进行分词，对英文/其他用正则匹配，保证与查询侧
        (QueryProcessor) 分词方式一致，有助于BM25正确匹配。
        
        参数:
            text: 输入的文本
        
        返回:
            过滤后的词项列表
        """
        tokens: List[str] = []

        # 用jieba对文本（包括中英文）进行分词
        raw_tokens = jieba.lcut(text)

        # 清洗分词，只保留字母数字和中文
        for token in raw_tokens:
            token = token.strip()
            if not token:
                continue
            # 跳过纯标点/空白符
            if re.fullmatch(r'[\s\W]+', token, re.UNICODE):
                continue
            tokens.append(token)
        
        # 若配置小写，统一转为小写
        if self.lowercase:
            tokens = [t.lower() for t in tokens]
        
        # 只保留不小于最小长度的词项
        terms = [t for t in tokens if len(t) >= self.min_term_length]
        
        return terms
    
    def get_corpus_stats(
        self,
        encoded_chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """计算编码后文本块集合的语料级统计信息。
        
        该方法为BM25Indexer提供以下统计:
        - 文档平均长度
        - 词项文档频率（DF，即有多少文档含有该词项）
        - 文档总数
        
        参数:
            encoded_chunks: encode()函数输出的统计字典列表
        
        返回:
            语料级统计字典：
            {
                "num_docs": int,                       # 文档数量
                "avg_doc_length": float,               # 平均文档长度
                "document_frequency": Dict[str, int]   # 词项->包含该词的文档数
            }
        """
        if not encoded_chunks:
            return {
                "num_docs": 0,
                "avg_doc_length": 0.0,
                "document_frequency": {}
            }
        
        num_docs = len(encoded_chunks)  # 文档数量
        total_length = sum(chunk["doc_length"] for chunk in encoded_chunks)  # 总词元数
        avg_doc_length = total_length / num_docs if num_docs > 0 else 0.0   # 平均文档长度
        
        # 计算每个词项的文档频率（DF）
        doc_freq: Dict[str, int] = {}
        for chunk_stats in encoded_chunks:
            # 每个chunk中出现的唯一词项，DF+1
            for term in chunk_stats["term_frequencies"].keys():
                doc_freq[term] = doc_freq.get(term, 0) + 1
        
        return {
            "num_docs": num_docs,
            "avg_doc_length": avg_doc_length,
            "document_frequency": doc_freq,
        }
