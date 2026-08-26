"""Citation Generator for generating structured reference information.

本模块用于根据检索结果生成引用信息，
使 MCP 工具可以返回格式化的引用，被 AI 助手用于来源标注。
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

from src.core.types import RetrievalResult


@dataclass
class Citation:
    """表示单个引用/参考文献。

    属性:
        index: 引用在列表中的索引，从1开始（用于展示为 [1], [2] 等）
        chunk_id: 原始内容块的唯一标识符
        source: 源文件路径或文档名
        page: 文档来源页码（如适用）
        score: 检索相关性分数
        text_snippet: 被引用内容的简短片段
        metadata: 额外元数据（标题、章节等）
    """
    index: int
    chunk_id: str
    source: str
    score: float
    text_snippet: str
    page: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为用于 JSON 序列化的字典。"""
        result = {
            "index": self.index,
            "chunk_id": self.chunk_id,
            "source": self.source,
            "score": round(self.score, 4),
            "text_snippet": self.text_snippet,
        }
        if self.page is not None:
            result["page"] = self.page
        if self.metadata:
            result["metadata"] = self.metadata
        return result


class CitationGenerator:
    """根据检索结果生成引用信息。

    本类将 RetrievalResult 对象转换为 Citation （引用）对象，
    包含正确的索引号及相关元数据的提取。

    示例:
        >>> generator = CitationGenerator()
        >>> results = [RetrievalResult(chunk_id="doc1_001", score=0.95, ...)]
        >>> citations = generator.generate(results)
        >>> print(citations[0].index)  # 1
        >>> print(citations[0].source)  # "docs/guide.pdf"
    """
    
    def __init__(
        self,
        snippet_max_length: int = 200,
        include_metadata_fields: Optional[List[str]] = None,
    ) -> None:
        """初始化 CitationGenerator。

        参数:
            snippet_max_length: text_snippet 摘要最大字符数（默认：200）
            include_metadata_fields: 可选，指定要包含在引用元数据中的字段。
                若为 None，默认包含 'title', 'section', 'chunk_index'。
        """
        self.snippet_max_length = snippet_max_length
        self.include_metadata_fields = include_metadata_fields or [
            "title", "section", "chunk_index", "doc_type"
        ]
    
    def generate(self, results: List[RetrievalResult]) -> List[Citation]:
        """根据检索结果生成引用对象列表。

        参数:
            results: 检索结果 RetrievalResult 对象列表

        返回:
            按 1 开始编号的 Citation 对象列表
        """
        citations = []
        
        for idx, result in enumerate(results, start=1):
            citation = self._create_citation(idx, result)
            citations.append(citation)
        
        return citations
    
    def _create_citation(self, index: int, result: RetrievalResult) -> Citation:
        """由单个 RetrievalResult 创建 Citation 对象。

        参数:
            index: 引用索引（从1开始）
            result: 待转换的 RetrievalResult

        返回:
            提取好信息的 Citation 对象
        """
        metadata = result.metadata or {}
        
        # 提取来源路径
        source = metadata.get("source_path", "unknown")
        
        # 提取页码 (可能为数字或字符串)
        page = metadata.get("page") or metadata.get("page_num")
        if page is not None:
            try:
                page = int(page)
            except (ValueError, TypeError):
                page = None
        
        # 生成内容摘要
        text_snippet = self._generate_snippet(result.text)
        
        # 提取选定元数据字段
        extra_metadata = {}
        for field_name in self.include_metadata_fields:
            if field_name in metadata and field_name not in ("source_path", "page", "page_num"):
                extra_metadata[field_name] = metadata[field_name]
        
        return Citation(
            index=index,
            chunk_id=result.chunk_id,
            source=source,
            score=result.score,
            text_snippet=text_snippet,
            page=page,
            metadata=extra_metadata,
        )
    
    def _generate_snippet(self, text: str) -> str:
        """生成内容摘要（如超长则截断）。

        参数:
            text: 完整文本内容

        返回:
            截断并加省略号的文本摘要
        """
        if not text:
            return ""
        
        # 去掉多余空白
        cleaned = " ".join(text.split())
        
        if len(cleaned) <= self.snippet_max_length:
            return cleaned
        
        # 截断并加省略号
        truncated = cleaned[:self.snippet_max_length].rsplit(" ", 1)[0]
        return truncated + "..."
    
    def format_citation_marker(self, index: int) -> str:
        """格式化引用标记（用于正文内嵌引用）。

        参数:
            index: 引用编号（从1开始）

        返回:
            形如 "[1]" 的引用标注
        """
        return f"[{index}]"
