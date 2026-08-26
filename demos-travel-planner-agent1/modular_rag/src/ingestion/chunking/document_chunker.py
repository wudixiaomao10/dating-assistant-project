"""Document chunking module - adapts libs.splitter for business layer.

本模块是业务层的文档分块适配器，将底层 libs.splitter （纯文本切分器）的输出结果转化为业务对象（Chunk），
实现切片 ID 生成、元数据继承、traceability 等业务增强，作为 Ingestion Pipeline 的桥接层。

主要业务增值点（相较于 libs.splitter）：
1. 分块 ID 生成：每个 Chunk 的 ID 可确定且唯一
2. 元数据继承：原文档的元数据可注入到各个 Chunk
3. chunk_index：标记在文档中的分块顺序
4. source_ref：建立父子溯源关系，便于追踪
5. 类型转换：str → Chunk（符合 core.types 约定）

设计原则：
- 适配器模式：连接通用文本分割工具与业务对象
- 配置驱动：通过 SplitterFactory 依据配置选择分割策略
- 可确定性：同一文档多次分割产出的 Chunk ID 保持一致
- 类型安全：输出保证符合 core.types.Chunk 合同
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, List

from src.core.types import Chunk, Document
from src.libs.splitter.splitter_factory import SplitterFactory

if TYPE_CHECKING:
    from src.core.settings import Settings


class DocumentChunker:
    """将业务文档对象（Document）转化为增强 Chunk 的高阶适配器。

    本类包装了底层文本分割器（libs），并在此基础上，增强：
    - 生成稳定唯一的分块 ID
    - 继承并拓展元数据
    - 维护文档追溯关系

    属性:
        _splitter: 底层文本分割器实例（libs 层）
        _settings: 切块行为配置

    使用示例:
        >>> from src.core.settings import load_settings
        >>> from src.core.types import Document
        >>> settings = load_settings("config/settings.yaml")
        >>> chunker = DocumentChunker(settings)
        >>> document = Document(
        ...     id="doc_123",
        ...     text="Long document content...",
        ...     metadata={"source_path": "data/report.pdf"}
        ... )
        >>> chunks = chunker.split_document(document)
        >>> print(f"Generated {len(chunks)} chunks")
        >>> print(f"First chunk ID: {chunks[0].id}")
        >>> print(f"First chunk index: {chunks[0].metadata['chunk_index']}")
    """
    
    def __init__(self, settings: Settings):
        """初始化 DocumentChunker，注入配置。

        参数:
            settings: 用于分割器实例化及分块配置，分割器配置位于 settings.splitter.*

        异常:
            ValueError: 分割器配置无效或 provider 未知时
        """
        self._settings = settings
        self._splitter = SplitterFactory.create(settings)  # 通过工厂模式获取底层分割器
    
    def split_document(self, document: Document) -> List[Chunk]:
        """将文档对象拆分成带有元数据的 Chunk（业务增强）。

        核心流程如下：
        1. 使用底层分割器拆分文本内容
        2. 对每个块生成确定性 ID
        3. 继承并增强原文档元数据
        4. 创建满足 core.types 约定的 Chunk 对象

        参数:
            document: 源文档对象（待拆分）

        返回值:
            拆分后、带业务增强的 Chunk 对象列表:
            - 唯一、确定性的 ID
            - 继承元数据 + chunk_index + source_ref
            - 类型满足 core.types.Chunk 约定

        异常:
            ValueError: 若文档无内容或结构无效时

        示例:
            >>> doc = Document(
            ...     id="doc_abc",
            ...     text="Section 1 content.\\n\\nSection 2 content.",
            ...     metadata={"source_path": "file.pdf", "title": "Report"}
            ... )
            >>> chunker = DocumentChunker(settings)
            >>> chunks = chunker.split_document(doc)
            >>> len(chunks) >= 1
            True
            >>> chunks[0].metadata["source_path"]
            'file.pdf'
            >>> chunks[0].metadata["chunk_index"]
            0
            >>> chunks[0].metadata["source_ref"]
            'doc_abc'
        """
        if not document.text or not document.text.strip():
            # 若文档无有效文本，则报错
            raise ValueError(f"Document {document.id} has no text content to split")
        
        # 步骤1：文本递交底层分割器进行拆分
        text_fragments = self._splitter.split_text(document.text)
        
        if not text_fragments:
            # 若拆分后无块，也视为异常
            raise ValueError(
                f"Splitter returned no chunks for document {document.id}. "
                f"Text length: {len(document.text)}"
            )
        
        # 步骤2：将文本块转为业务 Chunk，并增强元数据
        chunks: List[Chunk] = []
        for index, text in enumerate(text_fragments):
            chunk_id = self._generate_chunk_id(document.id, index, text)  # 唯一分块ID
            chunk_metadata = self._inherit_metadata(document, index, text)  # 继承并增强元数据
            
            chunk = Chunk(
                id=chunk_id,
                text=text,
                metadata=chunk_metadata
            )
            chunks.append(chunk)
        
        return chunks
    
    def _generate_chunk_id(self, doc_id: str, index: int, text: str) -> str:
        """生成唯一且确定性的 Chunk ID。

        ID 生成策略: {doc_id}_{index:04d}_{content_hash}
        - doc_id: 父文档id
        - index: 分块顺序（4位零填补）
        - content_hash: Chunk正文内容SHA256哈希前8位

        保证:
        - 唯一性: doc_id + index + content_hash 组合不会冲突
        - 可确定性: 同一输入多次调用输出一致
        - 可读性: 简洁结构便于溯源与排查

        参数:
            doc_id: 父文档ID
            index: 当前分块顺序（0开始）
            text: 当前分块文本内容

        返回:
            唯一分块ID字符串，如 doc_123_0000_c0535e4b

        示例:
            >>> chunker._generate_chunk_id("doc_123", 0, "Hello world")
            'doc_123_0000_c0535e4b'
        """
        # 利用 SHA256 计算正文哈希，取前8位以区分内容
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
        
        # 按 |doc_id|index|hash| 拼接
        return f"{doc_id}_{index:04d}_{content_hash}"
    
    def _inherit_metadata(self, document: Document, chunk_index: int, chunk_text: str = "") -> dict:
        """继承文档元数据，并加入 Chunk 专属字段。

        生成一个新字典（与原文档元数据无引用关系），包含：
        - 继承的 document.metadata 字段（浅拷贝）
        - chunk_index: 当前块在文档中的顺序
        - source_ref: 原文档ID
        - image_refs: 本 Chunk 文本中引用到的图片ID列表（自动从 [IMAGE: xxx] 占位符中提取）

        说明: 不会将文档级 images 字段下发到每个 Chunk 避免冗余。
        而是自动分析 Chunk 正文匹配 [IMAGE: xxx]，逐一提取 image_refs，便于下游 ImageCaptioner 处理。

        参数:
            document: 被继承元数据的源文档对象
            chunk_index: 当前 Chunk 的顺序号
            chunk_text: 当前 Chunk 的具体文本，用于提取 image_refs

        返回:
            已继承+增强后的元数据字典

        示例:
            >>> doc = Document(
            ...     id="doc_123",
            ...     text="Content",
            ...     metadata={"source_path": "file.pdf", "title": "Report"}
            ... )
            >>> metadata = chunker._inherit_metadata(doc, 2, "See [IMAGE: img_001]")
            >>> metadata["source_path"]
            'file.pdf'
            >>> metadata["chunk_index"]
            2
            >>> metadata["source_ref"]
            'doc_123'
            >>> metadata["image_refs"]
            ['img_001']
        """
        import re
        
        # 拷贝所有文档级元数据，浅拷贝即可（只包含基本类型字段时安全）
        chunk_metadata = document.metadata.copy()
        
        # 获取文档级图片列表，用于下方索引
        doc_images = document.metadata.get("images", [])
        
        # 移除文档级 images 字段，不直接传递到 Chunk
        chunk_metadata.pop("images", None)
        
        # 注入业务字段：chunk_index & source_ref
        chunk_metadata["chunk_index"] = chunk_index
        chunk_metadata["source_ref"] = document.id
        
        # 识别本 Chunk 文本中的 [IMAGE: xxx] 占位符，提取图片引用ID
        image_refs = []
        if chunk_text:
            # 匹配 [IMAGE: image_id] 占位片段，返回所有 image_id
            pattern = r'\[IMAGE:\s*([^\]]+)\]'
            matches = re.findall(pattern, chunk_text)
            image_refs = [m.strip() for m in matches]
        
        chunk_metadata["image_refs"] = image_refs
        
        # 若本 Chunk 确实引用了图片，构建 chunk_images（带完整metadata的图片信息列表）
        # 便于下游 ImageCaptioner 获取图片路径等属性
        chunk_images = []
        if image_refs and doc_images:
            # 构建 image_id → 元信息字典的索引，加速查找
            image_lookup = {img.get("id"): img for img in doc_images}
            for img_id in image_refs:
                if img_id in image_lookup:
                    chunk_images.append(image_lookup[img_id])
        
        # 若本 Chunk 关联了图片，则将 images 字段写入 metadata
        if chunk_images:
            chunk_metadata["images"] = chunk_images
        
        # 自动推断 page_num：若图片确实属于某页，以首个图片的 page 字段为准
        if chunk_images:
            chunk_metadata["page_num"] = chunk_images[0].get("page")
        
        return chunk_metadata
