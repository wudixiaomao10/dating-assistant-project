"""Response Builder for constructing MCP-formatted responses.

本模块用于构建符合 MCP 协议的标准响应，结合：
- 具有人类可读特性的 Markdown 内容及引用标记
- 机器消费的结构化引用数据
- 多模态内容（文本 + 图片）支持
- 空结果和错误情况的正确处理
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from mcp import types

from src.core.response.citation_generator import Citation, CitationGenerator
from src.core.types import RetrievalResult


@dataclass
class MCPToolResponse:
    """用于 MCP 工具的结构化响应。

    属性说明：
        content: 包含引用标记 [1]、[2] 等的人类可读 Markdown 内容
        citations: 结构化引用列表
        metadata: 响应附加元数据（如 query、result_count 等）
        is_empty: 搜索是否无结果
        image_contents: 多模态响应的 MCP ImageContent 列表
    """
    content: str
    citations: List[Citation] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    is_empty: bool = False
    image_contents: List[types.ImageContent] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为 MCP 协议字典格式。

        返回：
            包含 'content' 和 'structuredContent' 的字典。
        """
        return {
            "content": self.content,
            "structuredContent": {
                "citations": [c.to_dict() for c in self.citations],
                "metadata": self.metadata,
                "isEmpty": self.is_empty,
            }
        }
    
    def to_mcp_content(self) -> List[Union[types.TextContent, types.ImageContent]]:
        """转换为 MCP 内容块格式。

        返回：
            用于 MCP CallToolResult 的内容块列表，包含文本块及可选图片块。
        """
        blocks: List[Union[types.TextContent, types.ImageContent]] = [
            types.TextContent(
                type="text",
                text=self.content,
            )
        ]
        
        # 如包含图片内容则添加图片块（多模态响应）
        if self.image_contents:
            blocks.extend(self.image_contents)
        
        # 如含有结构化数据，则添加一块 JSON 格式文本
        if self.citations or self.metadata:
            import json
            structured = {
                "citations": [c.to_dict() for c in self.citations],
                "metadata": self.metadata,
                "has_images": len(self.image_contents) > 0,
                "image_count": len(self.image_contents),
            }
            blocks.append(
                types.TextContent(
                    type="text",
                    text=f"\n---\n**References (JSON):**\n```json\n{json.dumps(structured, ensure_ascii=False, indent=2)}\n```",
                )
            )
        
        return blocks
    
    @property
    def has_images(self) -> bool:
        """检查响应中是否包含图片。

        返回：
            若包含图片内容则为 True，否则为 False。
        """
        return len(self.image_contents) > 0


class ResponseBuilder:
    """根据检索结果构建 MCP 格式响应。

    本类将检索结果转换成结构化的 MCP 响应，
    包括内嵌引用标记的可读 Markdown，以及机器可用结构化引用数据。

    支持结果中 metadata 包含图片引用时的多模态响应。

    示例：
        >>> builder = ResponseBuilder()
        >>> results = [RetrievalResult(chunk_id="doc1_001", score=0.95, ...)]
        >>> response = builder.build(results, "What is Azure OpenAI?")
        >>> print(response.content)  # 带有引用标记的 Markdown
        >>> print(response.citations[0].source)  # "docs/guide.pdf"
        >>> print(response.has_images)  # 如果有图片则为 True
    """
    
    def __init__(
        self,
        citation_generator: Optional[CitationGenerator] = None,
        multimodal_assembler: Optional["MultimodalAssembler"] = None,
        max_results_in_content: int = 5,
        snippet_max_length: int = 300,
        enable_multimodal: bool = True,
    ) -> None:
        """初始化 ResponseBuilder。

        参数：
            citation_generator: 可选，CitationGenerator 实例。为 None 时则自动创建。
            multimodal_assembler: 可选，多模态组装器实例。为 None 且 enable_multimodal=True 时自动创建。
            max_results_in_content: Markdown 中最多展示多少条检索结果。
            snippet_max_length: 每条结果在内容中的最大字符数。
            enable_multimodal: 是否启用多模态响应（即包含图片块）。
        """
        self.citation_generator = citation_generator or CitationGenerator()
        self.max_results_in_content = max_results_in_content
        self.snippet_max_length = snippet_max_length
        self.enable_multimodal = enable_multimodal
        
        # 延迟加载多模态组装器以避免循环依赖
        self._multimodal_assembler = multimodal_assembler
    
    @property
    def multimodal_assembler(self) -> "MultimodalAssembler":
        """获取或创建多模态组装器实例。"""
        if self._multimodal_assembler is None:
            from src.core.response.multimodal_assembler import MultimodalAssembler
            self._multimodal_assembler = MultimodalAssembler()
        return self._multimodal_assembler
    
    def build(
        self,
        results: List[RetrievalResult],
        query: str,
        collection: Optional[str] = None,
        include_images: bool = True,
    ) -> MCPToolResponse:
        """根据检索结果构建 MCP 响应。

        参数：
            results: 检索结果列表。
            query: 用户原始查询。
            collection: 可选，集合名称。
            include_images: 是否在响应中包含图片（默认 True）。

        返回：
            MCPToolResponse，含格式化内容、引用和（可选）图片块。
        """
        # 处理空结果
        if not results:
            return self._build_empty_response(query, collection)
        
        # 生成引用信息
        citations = self.citation_generator.generate(results)
        
        # 构建 Markdown 内容
        content = self._build_markdown_content(results, citations, query)
        
        # 构建响应元数据
        metadata = self._build_metadata(query, collection, len(results))
        
        # 启用多模态且允许包含图片时，组装图片内容
        image_contents: List[types.ImageContent] = []
        if self.enable_multimodal and include_images:
            image_blocks = self.multimodal_assembler.assemble(results, collection)
            # 仅保留类型为 ImageContent 的块
            image_contents = [
                block for block in image_blocks
                if isinstance(block, types.ImageContent)
            ]
            if image_contents:
                metadata["has_images"] = True
                metadata["image_count"] = len(image_contents)
        
        return MCPToolResponse(
            content=content,
            citations=citations,
            metadata=metadata,
            is_empty=False,
            image_contents=image_contents,
        )
    
    def _build_empty_response(
        self,
        query: str,
        collection: Optional[str] = None,
    ) -> MCPToolResponse:
        """构建空结果（未找到相关内容）的响应。

        参数：
            query: 用户原始查询。
            collection: 可选集合名称。

        返回：
            指示未找到结果的 MCPToolResponse。
        """
        content = f"## 未找到相关结果\n\n"
        content += f"查询: **{query}**\n\n"
        
        if collection:
            content += f"在集合 `{collection}` 中未找到与查询相关的文档。\n\n"
        else:
            content += "未找到与查询相关的文档。\n\n"
        
        content += "**建议:**\n"
        content += "- 尝试使用不同的关键词\n"
        content += "- 检查是否已摄取相关文档\n"
        content += "- 扩大搜索范围（如不指定 collection）\n"
        
        metadata = self._build_metadata(query, collection, 0)
        
        return MCPToolResponse(
            content=content,
            citations=[],
            metadata=metadata,
            is_empty=True,
        )
    
    def _build_markdown_content(
        self,
        results: List[RetrievalResult],
        citations: List[Citation],
        query: str,
    ) -> str:
        """构建带内联引用的 Markdown 内容。

        参数：
            results: 检索结果列表
            citations: 引用对象列表
            query: 查询文本

        返回：
            格式化 Markdown 字符串。
        """
        lines = []
        
        # 标题区
        lines.append(f"## 检索结果\n")
        lines.append(f"针对查询 **\"{query}\"** 找到 {len(results)} 条相关结果:\n")
        
        # 结果段落
        display_count = min(len(results), self.max_results_in_content)
        
        for i, (result, citation) in enumerate(zip(results[:display_count], citations[:display_count])):
            marker = self.citation_generator.format_citation_marker(citation.index)
            
            # 格式化单条结果
            lines.append(f"### {marker} 结果 {citation.index}")
            lines.append(f"**相关度:** {citation.score:.2%}")
            lines.append(f"**来源:** `{citation.source}`")
            
            if citation.page is not None:
                lines.append(f"**页码:** {citation.page}")
            
            # 内容片段
            snippet = self._truncate_text(result.text, self.snippet_max_length)
            lines.append(f"\n> {snippet}\n")
        
        # 剩余结果指出
        if len(results) > display_count:
            remaining = len(results) - display_count
            lines.append(f"\n*...还有 {remaining} 条结果未显示*\n")
        
        # 引用来源区
        lines.append("\n---\n")
        lines.append("## 引用来源\n")
        
        for citation in citations:
            source_info = f"`{citation.source}`"
            if citation.page is not None:
                source_info += f" (p.{citation.page})"
            lines.append(f"- [{citation.index}] {source_info}")
        
        return "\n".join(lines)
    
    def _build_metadata(
        self,
        query: str,
        collection: Optional[str],
        result_count: int,
    ) -> Dict[str, Any]:
        """构建响应元数据。

        参数：
            query: 用户原始查询。
            collection: 集合名称。
            result_count: 检索结果数量。

        返回：
            元数据字典。
        """
        metadata = {
            "query": query,
            "result_count": result_count,
        }
        if collection:
            metadata["collection"] = collection
        return metadata
    
    def _truncate_text(self, text: str, max_length: int) -> str:
        """将文本截断为最大长度。

        参数：
            text: 待截断文本。
            max_length: 最大字符数。

        返回：
            截断后带省略号的文本。
        """
        if not text:
            return ""
        
        # 清理多余空白
        cleaned = " ".join(text.split())
        
        if len(cleaned) <= max_length:
            return cleaned
        
        # 按单词边界截断
        truncated = cleaned[:max_length].rsplit(" ", 1)[0]
        return truncated + "..."
