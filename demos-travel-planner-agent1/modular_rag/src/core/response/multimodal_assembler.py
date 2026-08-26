"""Multimodal Assembler for combining text and image content.

此模块用于组合多模态 MCP 响应，支持以下功能：
- 检测 chunk 元数据中的图片引用
- 读取图片文件并编码为 base64
- 构建符合 MCP 协议的 ImageContent 块

设计原则：
- 延迟加载：图片仅在明确请求时加载
- 错误鲁棒性：缺失图片不会影响文本回复
- 格式检测：自动根据文件内容推断 MIME 类型
"""

from __future__ import annotations

import base64
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from mcp import types

from src.core.types import RetrievalResult


logger = logging.getLogger(__name__)


# 支持的图片格式及其 MIME 类型映射
MIME_TYPE_MAP: Dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".svg": "image/svg+xml",
}

# 用于格式检测的魔数（文件头字节内容），当扩展名不可靠时使用
MAGIC_BYTES: Dict[bytes, str] = {
    b"\x89PNG\r\n\x1a\n": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
    b"GIF87a": "image/gif",
    b"GIF89a": "image/gif",
    b"RIFF": "image/webp",  # WebP 文件以 RIFF 开头
    b"BM": "image/bmp",
}

# 文本中的图片占位符正则匹配模式: [IMAGE: image_id]
IMAGE_PLACEHOLDER_PATTERN = re.compile(r"\[IMAGE:\s*([^\]]+)\]")


@dataclass
class ImageReference:
    """表示 chunk 内图片的引用信息。
    
    属性说明:
        image_id: 图片唯一标识
        file_path: 图片文件的文件系统路径
        page: （可选）图片在源文档中的页码
        text_offset: （可选）占位符在 chunk 文本中的字符偏移位置
        text_length: （可选）占位符的长度
        caption: （可选）由 ImageCaptioner 生成的图片描述
    """
    image_id: str
    file_path: Optional[str] = None
    page: Optional[int] = None
    text_offset: Optional[int] = None
    text_length: Optional[int] = None
    caption: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        return {
            "image_id": self.image_id,
            "file_path": self.file_path,
            "page": self.page,
            "text_offset": self.text_offset,
            "text_length": self.text_length,
            "caption": self.caption,
        }


@dataclass
class ImageContent:
    """加载后的图片内容，用于 MCP 协议响应。
    
    属性说明:
        image_id: 图片唯一标识
        data: base64 编码后的图片数据
        mime_type: MIME 类型（如 "image/png"）
        caption: （可选）图片描述
    """
    image_id: str
    data: str  # base64 编码
    mime_type: str
    caption: Optional[str] = None
    
    def to_mcp_content(self) -> types.ImageContent:
        """转换为 MCP ImageContent 协议块。
        
        返回:
            MCP ImageContent 对象，用于协议响应。
        """
        return types.ImageContent(
            type="image",
            data=self.data,
            mimeType=self.mime_type,
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        return {
            "image_id": self.image_id,
            "data": self.data,
            "mime_type": self.mime_type,
            "caption": self.caption,
        }


class MultimodalAssembler:
    """多模态内容组装器，用于从检索结果中组合文本和图片内容。
    
    本类实现了从 chunk 元数据中提取图片引用、加载图片文件，
    并组装符合 MCP 协议的文本与图片内容块的功能。
    
    示例:
        >>> assembler = MultimodalAssembler()
        >>> results = [RetrievalResult(chunk_id="doc1_001", ...)]
        >>> content_blocks = assembler.assemble(results)
        >>> # 返回 TextContent 和 ImageContent 块的列表
    
    参数说明:
        image_storage: 可选的 ImageStorage 实例，用于根据 image_id 查找路径。
            若为 None，则直接使用元数据中的文件路径。
        max_images_per_result: 每个检索结果最多包含的图片数量（默认 5 张）。
        include_captions: 是否以文本形式包含图片描述（默认 True）。
    """
    
    def __init__(
        self,
        image_storage: Optional[Any] = None,
        max_images_per_result: int = 5,
        include_captions: bool = True,
    ) -> None:
        """初始化 MultimodalAssembler。
        
        参数:
            image_storage: 可选，ImageStorage，用于解析图片路径。
            max_images_per_result: 每个检索结果最多包含的图片数。
            include_captions: 是否添加图片描述文本块。
        """
        self._image_storage = image_storage
        self.max_images_per_result = max_images_per_result
        self.include_captions = include_captions
    
    def extract_image_refs(
        self,
        result: RetrievalResult,
    ) -> List[ImageReference]:
        """从检索结果中提取图片引用信息。
        
        检查以下来源以寻找图片引用：
        1. 元数据中的 images 列表（结构化图片信息）
        2. 文本中的 [IMAGE: id] 占位符（备用方式）
        
        参数:
            result: 包含 chunk 数据的 RetrievalResult。
            
        返回:
            在结果中发现的 ImageReference 对象列表。
        """
        refs: List[ImageReference] = []
        metadata = result.metadata or {}
        
        # 主要来源：元数据中的结构化图片列表
        images_list = metadata.get("images", [])
        if isinstance(images_list, list):
            for img_info in images_list[:self.max_images_per_result]:
                if isinstance(img_info, dict) and "id" in img_info:
                    ref = ImageReference(
                        image_id=img_info["id"],
                        file_path=img_info.get("path"),
                        page=img_info.get("page"),
                        text_offset=img_info.get("text_offset"),
                        text_length=img_info.get("text_length"),
                    )
                    refs.append(ref)
        
        # Add captions if available
        captions = metadata.get("image_captions", {})
        if isinstance(captions, dict):
            for ref in refs:
                if ref.image_id in captions:
                    ref.caption = captions[ref.image_id]
        
        # Fallback: parse placeholders from text if no structured refs
        if not refs and result.text:
            placeholders = IMAGE_PLACEHOLDER_PATTERN.findall(result.text)
            for image_id in placeholders[:self.max_images_per_result]:
                image_id = image_id.strip()
                ref = ImageReference(
                    image_id=image_id,
                    caption=captions.get(image_id) if isinstance(captions, dict) else None,
                )
                refs.append(ref)
        
        return refs
    
    def resolve_image_path(
        self,
        ref: ImageReference,
        collection: Optional[str] = None,
    ) -> Optional[str]:
        """Resolve the filesystem path for an image reference.
        
        Args:
            ref: ImageReference to resolve.
            collection: Optional collection name for path construction.
            
        Returns:
            Absolute file path if found, None otherwise.
        """
        # Use explicit path if available
        if ref.file_path:
            path = Path(ref.file_path)
            if path.exists():
                return str(path.resolve())
        
        # Try ImageStorage lookup
        if self._image_storage is not None:
            try:
                path = self._image_storage.get_image_path(ref.image_id)
                if path and Path(path).exists():
                    return path
            except Exception as e:
                logger.warning(f"ImageStorage lookup failed for {ref.image_id}: {e}")
        
        # Convention-based path: data/images/{collection}/{image_id}.png
        if collection:
            from src.core.settings import resolve_path
            for ext in [".png", ".jpg", ".jpeg", ".webp"]:
                candidate = resolve_path(f"data/images/{collection}/{ref.image_id}{ext}")
                if candidate.exists():
                    return str(candidate.resolve())
        
        return None
    
    def load_image(
        self,
        file_path: str,
    ) -> Optional[ImageContent]:
        """Load and encode an image file.
        
        Args:
            file_path: Path to the image file.
            
        Returns:
            ImageContent with base64 data and MIME type, or None on failure.
        """
        try:
            path = Path(file_path)
            if not path.exists():
                logger.warning(f"Image file not found: {file_path}")
                return None
            
            # Read file content
            data = path.read_bytes()
            if not data:
                logger.warning(f"Empty image file: {file_path}")
                return None
            
            # Detect MIME type
            mime_type = self._detect_mime_type(path, data)
            
            # Encode to base64
            base64_data = base64.b64encode(data).decode("utf-8")
            
            return ImageContent(
                image_id=path.stem,
                data=base64_data,
                mime_type=mime_type,
            )
            
        except Exception as e:
            logger.error(f"Failed to load image {file_path}: {e}")
            return None
    
    def _detect_mime_type(
        self,
        path: Path,
        data: bytes,
    ) -> str:
        """Detect MIME type from file extension or magic bytes.
        
        Args:
            path: File path for extension detection.
            data: File content for magic byte detection.
            
        Returns:
            MIME type string (defaults to "image/png" if unknown).
        """
        # Try extension first
        suffix = path.suffix.lower()
        if suffix in MIME_TYPE_MAP:
            return MIME_TYPE_MAP[suffix]
        
        # Fallback to magic bytes
        for magic, mime_type in MAGIC_BYTES.items():
            if data.startswith(magic):
                return mime_type
        
        # Default to PNG
        logger.debug(f"Unknown image format for {path}, defaulting to image/png")
        return "image/png"
    
    def assemble_for_result(
        self,
        result: RetrievalResult,
        collection: Optional[str] = None,
    ) -> List[Union[types.TextContent, types.ImageContent]]:
        """Assemble multimodal content blocks for a single result.
        
        Args:
            result: RetrievalResult to process.
            collection: Optional collection name for path resolution.
            
        Returns:
            List of MCP content blocks (TextContent and ImageContent).
        """
        blocks: List[Union[types.TextContent, types.ImageContent]] = []
        
        # Extract image references
        refs = self.extract_image_refs(result)
        
        # Load and add images
        for ref in refs:
            # Resolve path
            file_path = self.resolve_image_path(ref, collection)
            if not file_path:
                logger.debug(f"Could not resolve path for image: {ref.image_id}")
                continue
            
            # Load image
            image_content = self.load_image(file_path)
            if image_content is None:
                continue
            
            # Update with reference info
            image_content.image_id = ref.image_id
            image_content.caption = ref.caption
            
            # Add image block
            blocks.append(image_content.to_mcp_content())
            
            # Add caption as text if enabled
            if self.include_captions and ref.caption:
                caption_text = f"**Image Caption ({ref.image_id}):** {ref.caption}"
                blocks.append(types.TextContent(type="text", text=caption_text))
        
        return blocks
    
    def assemble(
        self,
        results: List[RetrievalResult],
        collection: Optional[str] = None,
    ) -> List[Union[types.TextContent, types.ImageContent]]:
        """Assemble multimodal content blocks for multiple results.
        
        Args:
            results: List of RetrievalResult to process.
            collection: Optional collection name for path resolution.
            
        Returns:
            List of all MCP content blocks from all results.
        """
        all_blocks: List[Union[types.TextContent, types.ImageContent]] = []
        seen_image_ids: set = set()
        
        for result in results:
            blocks = self.assemble_for_result(result, collection)
            
            # Deduplicate images across results
            for block in blocks:
                if isinstance(block, types.ImageContent):
                    # Check if we've seen this image
                    # ImageContent doesn't have image_id, so we hash the data
                    data_hash = hash(block.data[:100])  # Use prefix for efficiency
                    if data_hash in seen_image_ids:
                        continue
                    seen_image_ids.add(data_hash)
                
                all_blocks.append(block)
        
        return all_blocks
    
    def has_images(self, result: RetrievalResult) -> bool:
        """Check if a result contains image references.
        
        Args:
            result: RetrievalResult to check.
            
        Returns:
            True if result has image references, False otherwise.
        """
        refs = self.extract_image_refs(result)
        return len(refs) > 0
    
    def count_images(self, results: List[RetrievalResult]) -> int:
        """Count total images across all results.
        
        Args:
            results: List of RetrievalResult to count.
            
        Returns:
            Total number of image references found.
        """
        total = 0
        for result in results:
            refs = self.extract_image_refs(result)
            total += len(refs)
        return total
