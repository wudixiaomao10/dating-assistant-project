"""Image Captioner transform，将图片描述信息（Caption）注入到分块内容中。

性能优化/关键特性:
1. 只处理真实在 chunk 文本中引用（[IMAGE: id] 占位符）的图片
2. 使用 Caption 缓存，避免同图片重复调用 Vision API
3. 跳过未引用图片的分块，不做多余处理
4. 对图片 Caption 生成采用并发+线程安全缓存优化
"""

import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Dict

from src.core.settings import Settings
from src.core.types import Chunk
from src.core.trace.trace_context import TraceContext
from src.ingestion.transform.base_transform import BaseTransform
from src.libs.llm.base_vision_llm import BaseVisionLLM, ImageInput
from src.libs.llm.llm_factory import LLMFactory
from src.observability.logger import get_logger

logger = get_logger(__name__)

# 图片占位符正则，形如: [IMAGE: some_id]
IMAGE_PLACEHOLDER_PATTERN = re.compile(r'\[IMAGE:\s*([^\]]+)\]')

# Vision API 调用最大并发线程数（低于文本LLM，因高时延/高成本）
DEFAULT_MAX_WORKERS = 3


class ImageCaptioner(BaseTransform):
    """
    通过 Vision LLM 为分块中引用的图片生成描述（Caption）。

    工作流程/亮点:
    - 仅处理 chunk text 内实际引用到的 [IMAGE:id] 占位图片
    - 使用线程安全的 Caption 缓存，避免重复的 Vision API 调用
    - 推动检索增强，方便后续在多模态/视觉内容中提升召回率
    """
    
    def __init__(
        self, 
        settings: Settings, 
        llm: Optional[BaseVisionLLM] = None
    ):
        self.settings = settings
        self.llm = None
        # Caption 缓存，结构: image_id -> caption 字符串（线程安全，用锁保护）
        self._caption_cache: Dict[str, str] = {}
        self._cache_lock = threading.Lock()
        
        # 检查是否配置并启用了 Vision LLM
        if self.settings.vision_llm and self.settings.vision_llm.enabled:
             try:
                 self.llm = llm or LLMFactory.create_vision_llm(settings)
             except Exception as e:
                 logger.error(f"Failed to initialize Vision LLM: {e}")
                 # 不抛错，fallback 成为 no-op
        else:
             logger.warning("Vision LLM is disabled or not configured. ImageCaptioner will skip processing.")
        
        self.prompt = self._load_prompt()
        
    def _load_prompt(self) -> str:
        """加载图片描述任务的 prompt（优先读取本地配置文件）"""
        # 默认基于相对路径。生产环境可根据需要调整为更健壮。
        from src.core.settings import resolve_path
        prompt_path = resolve_path("config/prompts/image_captioning.txt")
        if prompt_path.exists():
            return prompt_path.read_text(encoding="utf-8").strip()
        return "Describe this image in detail for indexing purposes."  # 默认英文

    def _find_referenced_image_ids(self, text: str) -> List[str]:
        """
        提取 chunk text 中真实引用到的图片 ID。

        参数:
            text: 分块文本内容
        返回:
            匹配到的图片 ID 列表（去除空格）
        """
        matches = IMAGE_PLACEHOLDER_PATTERN.findall(text)
        return [m.strip() for m in matches]

    def _get_caption(
        self, 
        img_id: str, 
        img_path: str, 
        trace: Optional[TraceContext] = None
    ) -> Optional[str]:
        """
        获取指定图片的 caption（先查缓存，无则调用 LLM 并缓存，线程安全）。

        参数:
            img_id: 图片唯一标识
            img_path: 图片文件路径
            trace: optional trace上下文

        返回:
            图片描述字符串, 获取失败返回 None
        """
        # 1. 先查缓存（线程安全）
        with self._cache_lock:
            if img_id in self._caption_cache:
                logger.debug(f"Caption cache hit for image {img_id}")
                return self._caption_cache[img_id]
        
        # 2. 校验图片路径有效性
        if not img_path or not Path(img_path).exists():
            logger.warning(f"Image path not found: {img_path}")
            return None
        
        # 3. Vision LLM 生成 caption
        try:
            image_input = ImageInput(path=img_path)
            response = self.llm.chat_with_image(
                text=self.prompt,
                image=image_input,
                trace=trace
            )
            caption = response.content
            
            # 4. 结果缓存（线程安全写入）
            with self._cache_lock:
                self._caption_cache[img_id] = caption
            logger.debug(f"Generated and cached caption for image {img_id}")
            
            return caption
            
        except Exception as e:
            logger.error(f"Failed to caption image {img_path}: {e}")
            return None

    def transform(
        self,
        chunks: List[Chunk],
        trace: Optional[TraceContext] = None
    ) -> List[Chunk]:
        """
        分块批量处理——识别并为 [IMAGE:id] 引用补充图片描述。

        工作过程:
        - 跳过未启用 vision LLM 时
        - 构建所有图片 ID 到元信息的索引表（image_lookup）
        - 仅收集/处理 chunk 文本中真实引用到的图片
        - 并发生成每个唯一图片的描述后，逐个将 caption 注入到 chunk 的 text/metadata
        """
        if not self.llm:
            return chunks
        
        # 1. 构建文档内所有图片的元数据查找表:image_lookup
        image_lookup: Dict[str, dict] = {}
        for chunk in chunks:
            if chunk.metadata and "images" in chunk.metadata:
                for img_meta in chunk.metadata.get("images", []):
                    img_id = img_meta.get("id")
                    if img_id and img_id not in image_lookup:
                        image_lookup[img_id] = img_meta
        
        logger.info(f"Found {len(image_lookup)} unique images in document")
        
        # 2. 新文档时清空缓存
        with self._cache_lock:
            self._caption_cache.clear()
        
        # 3. 遍历所有 chunk, 收集需要 caption 的唯一图片 img_id -> img_path
        images_to_caption: Dict[str, str] = {}
        for chunk in chunks:
            referenced_ids = self._find_referenced_image_ids(chunk.text)
            for img_id in referenced_ids:
                if img_id not in images_to_caption:
                    img_meta = image_lookup.get(img_id)
                    if img_meta and img_meta.get("path"):
                        images_to_caption[img_id] = img_meta.get("path")
        
        # 4. 并发生成所有待描述图片的 caption（填充缓存）
        if images_to_caption:
            self._generate_captions_parallel(images_to_caption, trace)
        
        # 5. 二次遍历 chunk，把 caption 注入（text + metadata）
        processed_chunks = []
        total_captions_added = 0
        
        for chunk in chunks:
            referenced_ids = self._find_referenced_image_ids(chunk.text)
            
            if not referenced_ids:
                processed_chunks.append(chunk)
                continue
            
            new_text = chunk.text
            captions = []
            
            for img_id in referenced_ids:
                img_id_stripped = img_id.strip()
                
                # 从缓存取 caption（已由并发预先填充）
                with self._cache_lock:
                    caption = self._caption_cache.get(img_id_stripped)
                
                if caption:
                    captions.append({"id": img_id_stripped, "caption": caption})
                    
                    placeholder = f"[IMAGE: {img_id}]"
                    replacement = f"[IMAGE: {img_id}]\n(Description: {caption})"
                    new_text = new_text.replace(placeholder, replacement)
                    total_captions_added += 1
                    
            chunk.text = new_text
            
            # 保存图片描述到 chunk.metadata['image_captions']
            if captions:
                if "image_captions" not in chunk.metadata:
                    chunk.metadata["image_captions"] = []
                chunk.metadata["image_captions"].extend(captions)
            
            processed_chunks.append(chunk)
        
        # API 实际调用次数 = 缓存数量
        with self._cache_lock:
            api_calls = len(self._caption_cache)
        logger.info(f"Added {total_captions_added} captions, API calls: {api_calls}")
            
        return processed_chunks
    
    def _generate_captions_parallel(
        self, 
        images_to_caption: Dict[str, str],
        trace: Optional[TraceContext] = None
    ) -> None:
        """
        并发批量生成多个图片描述。

        参数:
            images_to_caption: 字典 img_id -> img_path
            trace: 可选的 trace 上下文
        """
        if not images_to_caption:
            return
        
        max_workers = min(DEFAULT_MAX_WORKERS, len(images_to_caption))
        logger.debug(f"Generating captions for {len(images_to_caption)} images (max_workers={max_workers})")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self._get_caption, img_id, img_path, trace): img_id
                for img_id, img_path in images_to_caption.items()
            }
            
            for future in as_completed(futures):
                img_id = futures[future]
                try:
                    caption = future.result()
                    if caption:
                        logger.debug(f"Caption generated for {img_id}")
                except Exception as e:
                    logger.error(f"Failed to generate caption for {img_id}: {e}")
