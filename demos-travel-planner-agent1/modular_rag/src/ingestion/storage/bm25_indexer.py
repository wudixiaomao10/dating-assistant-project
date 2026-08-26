"""BM25索引器，用于构建和查询倒排索引。

本模块实现了BM25索引组件，主要功能包括：
- 计算IDF（逆文档频率）得分
- 构建倒排索引结构
- 持久化和加载索引到磁盘
- 支持增量更新

设计原则：
- 幂等性：重建相同输入必然得到相同结果
- 可观测性：支持TraceContext便于未来集成
- 持久性：索引保存在data/db/bm25/目录下
- 确定性：同一语料必然产生相同的IDF分数
"""

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple


class BM25Indexer:
    """构建和查询BM25倒排索引的索引器。
    
    本索引器接收来自SparseEncoder的术语统计信息，
    构建可查询的BM25索引，包括IDF（逆文档频率）分数和倒排列表。

    索引结构：
        {
            "metadata": {        # 元信息
                "num_docs": int,         # 文档总数
                "avg_doc_length": float, # 文档平均长度
                "total_terms": int       # 术语总数
            },
            "index": {
                "term": {          # 术语
                    "idf": float,         # 逆文档频率
                    "df": int,            # 文档频率，即包含此term的文档数量
                    "postings": [         # 倒排文档列表
                        {"chunk_id": str, "tf": int, "doc_length": int},
                        ...
                    ]
                },
                ...
            }
        }
    
    BM25 IDF公式：
        IDF(term) = log((N - df + 0.5) / (df + 0.5))
        
        其中：
        - N ：文档总数
        - df：包含该term的文档数量（文档频率）

    示例：
        >>> indexer = BM25Indexer(index_dir="data/db/bm25")
        >>> 
        >>> # 通过SparseEncoder输出构建索引
        >>> term_stats = [
        ...     {"chunk_id": "1", "term_frequencies": {"hello": 2, "world": 1}, "doc_length": 3},
        ...     {"chunk_id": "2", "term_frequencies": {"hello": 1, "python": 1}, "doc_length": 2}
        ... ]
        >>> indexer.build(term_stats)
        >>> 
        >>> # 查询索引
        >>> results = indexer.query(["hello"], top_k=2)
        >>> len(results) <= 2  # True
    """
    
    def __init__(
        self,
        index_dir: str = "data/db/bm25",
        k1: float = 1.5,
        b: float = 0.75,
    ):
        """初始化BM25Indexer。
        
        参数:
            index_dir: 存储索引文件的目录（默认: data/db/bm25）
            k1: BM25的词频饱和参数（默认：1.5）
            b: BM25的长度归一化参数（默认：0.75）
        
        异常:
            ValueError: 如果k1或b超出有效范围，则抛出异常
        """
        if k1 <= 0:
            raise ValueError(f"k1 must be > 0, got {k1}")
        if not 0 <= b <= 1:
            raise ValueError(f"b must be in [0, 1], got {b}")
        
        self.index_dir = Path(index_dir)
        self.k1 = k1
        self.b = b
        
        # 内存中的索引结构
        self._index: Dict[str, Dict[str, Any]] = {}
        self._metadata: Dict[str, Any] = {}
        
    def build(
        self,
        term_stats: List[Dict[str, Any]],
        collection: str = "default",
        trace: Optional[Any] = None,
    ) -> None:
        """从term_stats构建BM25索引。

        步骤如下：
        1. 计算全局语料统计（N, avg_doc_length, DF）
        2. 对每个词语计算IDF
        3. 构建带有倒排表的倒排索引
        4. 持久化存盘
        
        参数:
            term_stats: SparseEncoder.encode()返回的统计信息列表
                每个元素需包括: chunk_id, term_frequencies, doc_length
            collection: 索引所属的集合名，便于归档（默认："default"）
            trace: 可选TraceContext，方便观测
        
        异常:
            ValueError: term_stats为空或结构非法时抛出
        
        示例:
            >>> term_stats = [
            ...     {
            ...         "chunk_id": "doc1_chunk0",
            ...         "term_frequencies": {"machine": 2, "learning": 1},
            ...         "doc_length": 3
            ...     }
            ... ]
            >>> indexer.build(term_stats, collection="my_docs")
        """
        if not term_stats:
            raise ValueError("Cannot build index from empty term_stats")
        
        # 验证term_stats结构
        self._validate_term_stats(term_stats)
        
        # 步骤1: 计算全局语料统计
        num_docs = len(term_stats)
        total_length = sum(stat["doc_length"] for stat in term_stats)
        avg_doc_length = total_length / num_docs if num_docs > 0 else 0.0
        
        # 计算每个术语的文档频率（DF）
        doc_freq: Dict[str, int] = {}
        for stat in term_stats:
            for term in stat["term_frequencies"].keys():
                doc_freq[term] = doc_freq.get(term, 0) + 1
        
        # 步骤2: 构建包含IDF的倒排索引
        index: Dict[str, Dict[str, Any]] = {}
        
        for term, df in doc_freq.items():
            # 用BM25公式计算IDF分数
            idf = self._calculate_idf(num_docs, df)
            
            # 构建该词语的倒排表
            postings = []
            for stat in term_stats:
                tf = stat["term_frequencies"].get(term, 0)
                if tf > 0:  # 只包含包含此term的文档
                    postings.append({
                        "chunk_id": stat["chunk_id"],
                        "tf": tf,
                        "doc_length": stat["doc_length"]
                    })
            
            index[term] = {
                "idf": idf,
                "df": df,
                "postings": postings
            }
        
        # 步骤3: 存储元信息
        self._metadata = {
            "num_docs": num_docs,
            "avg_doc_length": avg_doc_length,
            "total_terms": len(index),
            "collection": collection,
        }
        
        self._index = index
        
        # 步骤4: 持久化到磁盘
        self._save(collection)
    
    def load(
        self,
        collection: str = "default",
        trace: Optional[Any] = None,
    ) -> bool:
        """从磁盘加载索引。

        参数:
            collection: 要加载的集合名
            trace: 可选TraceContext，用于观测

        返回：
            成功加载索引则返回True，否则返回False

        异常:
            ValueError: 索引文件损坏时抛出
        """
        index_path = self._get_index_path(collection)
        
        if not index_path.exists():
            return False
        
        try:
            with open(index_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 验证文件结构
            if "metadata" not in data or "index" not in data:
                raise ValueError(f"Invalid index file structure: missing metadata or index")
            
            self._metadata = data["metadata"]
            self._index = data["index"]
            
            return True
            
        except json.JSONDecodeError as e:
            raise ValueError(f"Corrupted index file at {index_path}: {e}")
    
    def query(
        self,
        query_terms: List[str],
        top_k: int = 10,
        trace: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """使用BM25打分查询索引。

        参数:
            query_terms: 查询的关键词列表
            top_k: 返回结果数量上限
            trace: 可选TraceContext

        返回:
            返回按BM25得分降序排的结果列表，格式为{"chunk_id": str, "score": float}

        异常:
            ValueError: 未加载索引，或查询为空时报错

        示例:
            >>> indexer.load("my_docs")
            >>> results = indexer.query(["machine", "learning"], top_k=5)
            >>> results[0]["score"] > 0  # 有匹配时为真
        """
        if not self._index:
            raise ValueError("Index not loaded. Call load() or build() first.")
        
        if not query_terms:
            raise ValueError("query_terms cannot be empty")
        
        # 查询term转为小写，保证与索引一致（SparseEncoder在构建时会小写化）
        query_terms = [t.lower() for t in query_terms]
        
        # 计算所有文档的BM25得分
        scores: Dict[str, float] = {}
        
        for term in query_terms:
            if term not in self._index:
                continue  # 查询term不在索引中，跳过
            
            term_data = self._index[term]
            idf = term_data["idf"]
            
            for posting in term_data["postings"]:
                chunk_id = posting["chunk_id"]
                tf = posting["tf"]
                doc_length = posting["doc_length"]
                
                # 此term对该文档的BM25得分
                term_score = self._calculate_bm25_score(
                    tf=tf,
                    doc_length=doc_length,
                    avg_doc_length=self._metadata["avg_doc_length"],
                    idf=idf
                )
                
                scores[chunk_id] = scores.get(chunk_id, 0.0) + term_score
        
        # 得分降序排序，只返回top_k条
        sorted_results = sorted(
            [{"chunk_id": cid, "score": score} for cid, score in scores.items()],
            key=lambda x: x["score"],
            reverse=True
        )
        
        return sorted_results[:top_k]
    
    def rebuild(
        self,
        term_stats: List[Dict[str, Any]],
        collection: str = "default",
        trace: Optional[Any] = None,
    ) -> None:
        """从头重建索引（对build的语义别名，更明确意图）。

        该方法方便表达“覆盖原索引”的意图。

        参数:
            term_stats: SparseEncoder输出的统计
            collection: 集合名
            trace: 可选TraceContext
        """
        self.build(term_stats, collection, trace)

    def add_documents(
        self,
        term_stats: List[Dict[str, Any]],
        collection: str = "default",
        doc_id: Optional[str] = None,
        trace: Optional[Any] = None,
    ) -> None:
        """增量添加文档到BM25索引。

        会先加载已有索引（如有），可选地删除doc_id对应的旧倒排项（支持幂等重录入），
        合并新term stats，重新计算IDF并持久化。

        参数:
            term_stats: 新文档的编码结果（来自SparseEncoder.encode()）
            collection: 集合名。
            doc_id: 如果指定，将先移除chunk_id以doc_id为前缀的旧记录（支持幂等重录入）
            trace: 可选TraceContext。
        """
        if not term_stats:
            return

        self._validate_term_stats(term_stats)

        # 加载已有索引（如不存在则新建）
        if not self._index:
            self.load(collection)

        # 重录入场景，先移除旧文档倒排项
        if doc_id and self._index:
            self.remove_document(doc_id, collection)

        # 根据当前索引倒排表，重建已存在term_stats结构
        existing_stats: Dict[str, Dict[str, Any]] = {}  # chunk_id -> stat
        for term, term_data in self._index.items():
            for posting in term_data["postings"]:
                cid = posting["chunk_id"]
                if cid not in existing_stats:
                    existing_stats[cid] = {
                        "chunk_id": cid,
                        "term_frequencies": {},
                        "doc_length": posting["doc_length"],
                    }
                existing_stats[cid]["term_frequencies"][term] = posting["tf"]

        # 合并：history + 新增
        combined = list(existing_stats.values()) + list(term_stats)

        # 重新构建完整索引
        self.build(combined, collection, trace)

    def remove_document(
        self,
        doc_id: str,
        collection: str = "default",
    ) -> bool:
        """移除指定文档对应的所有倒排项。

        （如未加载会先自动加载索引）
        会移除所有chunk_id以doc_id为前缀的倒排项，重算统计并存盘。

        参数:
            doc_id: 文档ID或前缀。所有chunk_id以doc_id为前缀的文档均会被移除。
            collection: 集合名。

        返回:
            如果有倒排项被移除则返回True，否则False。
        """
        if not self._index:
            if not self.load(collection):
                return False

        removed_any = False
        terms_to_delete: list[str] = []

        for term, term_data in self._index.items():
            original_len = len(term_data["postings"])
            term_data["postings"] = [
                p for p in term_data["postings"]
                if not p["chunk_id"].startswith(doc_id)
            ]
            if len(term_data["postings"]) < original_len:
                removed_any = True
            # 标记倒排表为空的术语，稍后清理
            if not term_data["postings"]:
                terms_to_delete.append(term)
            else:
                term_data["df"] = len(term_data["postings"])

        # 删除所有没有倒排项的术语
        for term in terms_to_delete:
            del self._index[term]

        if removed_any:
            # 重新计算全局meta信息
            all_chunk_ids: set[str] = set()
            total_length = 0
            for td in self._index.values():
                for p in td["postings"]:
                    all_chunk_ids.add(p["chunk_id"])
                    total_length += p["doc_length"]

            num_docs = len(all_chunk_ids)
            avg_doc_length = total_length / num_docs if num_docs else 0.0

            # 重新计算IDF分数
            for td in self._index.values():
                td["idf"] = self._calculate_idf(num_docs, td["df"])

            self._metadata = {
                "num_docs": num_docs,
                "avg_doc_length": avg_doc_length,
                "total_terms": len(self._index),
                "collection": collection,
            }
            self._save(collection)

        return removed_any
    
    # ===== 私有工具方法 =====
    
    def _calculate_idf(self, num_docs: int, df: int) -> float:
        """用BM25公式计算IDF。

        公式: IDF(term) = log((N - df + 0.5) / (df + 0.5))
        
        参数:
            num_docs: 语料库总文档数
            df: 该词出现的文档数

        返回:
            IDF得分（若为常用词可能为负）
        """
        return math.log((num_docs - df + 0.5) / (df + 0.5))
    
    def _calculate_bm25_score(
        self,
        tf: int,
        doc_length: int,
        avg_doc_length: float,
        idf: float
    ) -> float:
        """计算单个term在单个文档中的BM25得分。

        公式: score = IDF * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (doc_length / avg_doc_length)))
        
        参数:
            tf: 该词在文档中的出现次数
            doc_length: 文档长度（总词数）
            avg_doc_length: 语料平均文档长度
            idf: 该词的逆文档频率

        返回:
            此term对该文档BM25得分的贡献值
        """
        # 避免除零错误
        if avg_doc_length == 0:
            avg_doc_length = 1.0
        
        # BM25打分公式实现
        numerator = tf * (self.k1 + 1)
        denominator = tf + self.k1 * (1 - self.b + self.b * (doc_length / avg_doc_length))
        
        return idf * (numerator / denominator)
    
    def _validate_term_stats(self, term_stats: List[Dict[str, Any]]) -> None:
        """检查term_stats结构合法性。

        异常:
            ValueError: 检查失败
        """
        for i, stat in enumerate(term_stats):
            if not isinstance(stat, dict):
                raise ValueError(f"term_stats[{i}] must be a dict, got {type(stat)}")
            
            required_fields = ["chunk_id", "term_frequencies", "doc_length"]
            for field in required_fields:
                if field not in stat:
                    raise ValueError(f"term_stats[{i}] missing required field: {field}")
            
            if not isinstance(stat["term_frequencies"], dict):
                raise ValueError(
                    f"term_stats[{i}]['term_frequencies'] must be dict, "
                    f"got {type(stat['term_frequencies'])}"
                )
            
            if not isinstance(stat["doc_length"], int) or stat["doc_length"] < 0:
                raise ValueError(
                    f"term_stats[{i}]['doc_length'] must be non-negative int, "
                    f"got {stat['doc_length']}"
                )
    
    def _get_index_path(self, collection: str) -> Path:
        """获取索引文件路径。
        
        参数:
            collection: 集合名
        
        返回:
            索引文件的路径
        """
        return self.index_dir / f"{collection}_bm25.json"
    
    def _save(self, collection: str) -> None:
        """保存索引到磁盘。

        参数:
            collection: 集合名
        """
        # 确保目录存在
        self.index_dir.mkdir(parents=True, exist_ok=True)
        
        index_path = self._get_index_path(collection)
        
        # 准备写入的数据结构
        data = {
            "metadata": self._metadata,
            "index": self._index
        }
        
        # 原子写入（先写临时文件，再重命名）
        temp_path = index_path.with_suffix('.tmp')
        try:
            with open(temp_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            # 原子重命名
            temp_path.replace(index_path)
            
        except Exception as e:
            # 写入失败时删除临时文件
            if temp_path.exists():
                temp_path.unlink()
            raise
