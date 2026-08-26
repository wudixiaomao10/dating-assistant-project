"""元数据增强转换器：基于规则 + 可选LLM增强。"""

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path

from src.core.settings import Settings, resolve_path
from src.core.types import Chunk
from src.core.trace.trace_context import TraceContext
from src.ingestion.transform.base_transform import BaseTransform
from src.libs.llm.llm_factory import LLMFactory
from src.libs.llm.base_llm import BaseLLM, Message
from src.observability.logger import get_logger

logger = get_logger(__name__)

# LLM调用的并发线程池默认最大工作数
DEFAULT_MAX_WORKERS = 5


class MetadataEnricher(BaseTransform):
    """
    丰富chunk元数据，自动生成标题、摘要和标签。

    处理流程：
        1. 基于规则的增强：从内容中提取基础元数据
        2. （可选）LLM增强：生成更具语义的元数据
        3. LLM失败时，自动回退到规则增强

    输出元数据结构：
        - title: 简要标题/小节名
        - summary: 简要内容摘要
        - tags: 相关主题/关键字列表
        - enriched_by: "rule" 或 "llm"

    配置项（见settings.yaml）:
        - ingestion.metadata_enricher.use_llm: 是否启用LLM
        - ingestion.metadata_enricher.prompt_path: 自定义prompt文件路径

    设计原则：
        - 平滑降级：LLM错误不影响整体流程
        - 原子处理：各chunk独立增强
        - 可观测：元数据内记录enriched_by
    """
    
    def __init__(
        self,
        settings: Settings,
        llm: Optional[BaseLLM] = None,
        prompt_path: Optional[str] = None
    ):
        """
        初始化元数据增强器。

        参数说明:
            settings: 应用配置
            llm: 可选LLM实例 (用于测试；如为None自动创建)
            prompt_path: 可选，自定义prompt路径
        """
        self.settings = settings
        self._llm = llm
        self._prompt_template: Optional[str] = None
        self._prompt_path = prompt_path or str(resolve_path("config/prompts/metadata_enrichment.txt"))
        
        # 判断是否需要使用LLM
        enricher_config = {}
        if hasattr(settings, 'ingestion') and settings.ingestion is not None:
            ingestion_config = settings.ingestion
            # 检查 ingestion 是否有 metadata_enricher 属性（dataclass）或为dict
            if hasattr(ingestion_config, 'metadata_enricher') and ingestion_config.metadata_enricher:
                enricher_config = ingestion_config.metadata_enricher
            elif isinstance(ingestion_config, dict):
                enricher_config = ingestion_config.get('metadata_enricher', {})
        
        self.use_llm = enricher_config.get('use_llm', False) if enricher_config else False
        
    @property
    def llm(self) -> Optional[BaseLLM]:
        """懒加载LLM实例。"""
        if self.use_llm and self._llm is None:
            try:
                self._llm = LLMFactory.create(self.settings)
                logger.info("LLM模型已初始化用于元数据增强")
            except Exception as e:
                logger.warning(f"初始化LLM失败: {e}。回退至规则增强。")
                self.use_llm = False
        return self._llm
    
    def transform(
        self,
        chunks: List[Chunk],
        trace: Optional[TraceContext] = None
    ) -> List[Chunk]:
        """
        增强chunks的元数据。

        参数:
            chunks: 需要增强的chunk列表
            trace: 可选跟踪上下文
        
        返回:
            增强后的chunk列表（顺序不变）
        """
        if not chunks:
            return []
        
        # 如果LLM可用，使用并发处理
        if self.use_llm and self.llm:
            return self._transform_parallel(chunks, trace)
        else:
            return self._transform_sequential(chunks, trace)
    
    def _enrich_single_chunk(
        self, 
        chunk: Chunk, 
        trace: Optional[TraceContext] = None
    ) -> Tuple[Chunk, str, Optional[str]]:
        """
        增强单个chunk（线程安全）。

        参数：
            chunk: 待增强chunk
            trace: 跟踪上下文
        
        返回:
            (增强后的chunk, enriched_by, 错误信息)
        """
        try:
            # 步骤1：基于规则增强
            rule_metadata = self._rule_based_enrich(chunk.text)
            
            # 步骤2：LLM增强（如果配置可用）
            if self.use_llm and self.llm:
                llm_metadata = self._llm_enrich(chunk.text, trace)
                
                if llm_metadata:
                    enriched_metadata = llm_metadata
                    enriched_by = "llm"
                else:
                    enriched_metadata = rule_metadata
                    enriched_by = "rule"
                    enriched_metadata['enrich_fallback_reason'] = "llm_failed"
            else:
                enriched_metadata = rule_metadata
                enriched_by = "rule"
            
            final_metadata = {
                **(chunk.metadata or {}),
                **enriched_metadata,
                'enriched_by': enriched_by
            }
            
            enriched_chunk = Chunk(
                id=chunk.id,
                text=chunk.text,
                metadata=final_metadata,
                source_ref=chunk.source_ref
            )
            return (enriched_chunk, enriched_by, None)
            
        except Exception as e:
            logger.error(f"增强chunk失败 {chunk.id}: {e}")
            text_preview = ""
            if chunk.text:
                text_preview = chunk.text[:100] + '...' if len(chunk.text) > 100 else chunk.text
            minimal_metadata = {
                **(chunk.metadata or {}),
                'title': 'Untitled',
                'summary': text_preview,
                'tags': [],
                'enriched_by': 'error',
                'enrich_error': str(e)
            }
            enriched_chunk = Chunk(
                id=chunk.id,
                text=chunk.text or "",
                metadata=minimal_metadata,
                source_ref=chunk.source_ref
            )
            return (enriched_chunk, "error", str(e))
    
    def _transform_parallel(
        self, 
        chunks: List[Chunk], 
        trace: Optional[TraceContext] = None
    ) -> List[Chunk]:
        """
        并发处理chunks（多线程）。

        参数见transform。
        """
        max_workers = min(DEFAULT_MAX_WORKERS, len(chunks))
        enriched_chunks = [None] * len(chunks)
        llm_enhanced_count = 0
        fallback_count = 0
        
        logger.debug(f"并发处理{len(chunks)}个chunk (max_workers={max_workers})")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # future对象与chunk索引建立映射
            future_to_idx = {
                executor.submit(self._enrich_single_chunk, chunk, trace): idx
                for idx, chunk in enumerate(chunks)
            }
            
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    enriched_chunk, enriched_by, error = future.result()
                    enriched_chunks[idx] = enriched_chunk
                    
                    if enriched_by == "llm":
                        llm_enhanced_count += 1
                    elif enriched_by == "rule" and error is None:
                        fallback_count += 1
                except Exception as e:
                    logger.error(f"并发增强异常: {e}")
                    enriched_chunks[idx] = chunks[idx]
        
        success_count = sum(1 for c in enriched_chunks if c is not None)
        
        if trace:
            trace.record_stage("metadata_enricher", {
                "total_chunks": len(chunks),
                "success_count": success_count,
                "llm_enhanced_count": llm_enhanced_count,
                "fallback_count": fallback_count,
                "use_llm": self.use_llm,
                "parallel": True,
                "max_workers": max_workers
            })
        
        logger.info(
            f"增强完成 {success_count}/{len(chunks)} （LLM: {llm_enhanced_count}, 回退: {fallback_count}）"
        )
        
        return enriched_chunks
    
    def _transform_sequential(
        self, 
        chunks: List[Chunk], 
        trace: Optional[TraceContext] = None
    ) -> List[Chunk]:
        """
        顺序处理chunks（LLM不可用时）。

        参数见transform。
        """
        enriched_chunks = []
        success_count = 0
        llm_enhanced_count = 0
        fallback_count = 0
        
        for chunk in chunks:
            try:
                # 步骤1：总是执行规则增强
                rule_metadata = self._rule_based_enrich(chunk.text)
                
                # 步骤2：可选LLM增强
                if self.use_llm and self.llm:
                    llm_metadata = self._llm_enrich(chunk.text, trace)
                    
                    if llm_metadata:
                        # LLM增强成功
                        enriched_metadata = llm_metadata
                        enriched_by = "llm"
                        llm_enhanced_count += 1
                    else:
                        # LLM增强失败，使用规则增强
                        enriched_metadata = rule_metadata
                        enriched_by = "rule"
                        fallback_count += 1
                        enriched_metadata['enrich_fallback_reason'] = "llm_failed"
                else:
                    # 仅用规则增强
                    enriched_metadata = rule_metadata
                    enriched_by = "rule"
                
                # 与原始metadata合并
                final_metadata = {
                    **(chunk.metadata or {}),
                    **enriched_metadata,
                    'enriched_by': enriched_by
                }
                
                # 生成增强后的chunk
                enriched_chunk = Chunk(
                    id=chunk.id,
                    text=chunk.text,
                    metadata=final_metadata,
                    source_ref=chunk.source_ref
                )
                enriched_chunks.append(enriched_chunk)
                success_count += 1
                
            except Exception as e:
                # 错误原子处理，保底
                logger.error(f"增强chunk失败 {chunk.id}: {e}")
                text_preview = ""
                if chunk.text:
                    text_preview = chunk.text[:100] + '...' if len(chunk.text) > 100 else chunk.text
                minimal_metadata = {
                    **(chunk.metadata or {}),
                    'title': 'Untitled',
                    'summary': text_preview,
                    'tags': [],
                    'enriched_by': 'error',
                    'enrich_error': str(e)
                }
                enriched_chunk = Chunk(
                    id=chunk.id,
                    text=chunk.text or "",  # 保证text非None
                    metadata=minimal_metadata,
                    source_ref=chunk.source_ref
                )
                enriched_chunks.append(enriched_chunk)
        
        # 记录trace
        if trace:
            trace.record_stage("metadata_enricher", {
                "total_chunks": len(chunks),
                "success_count": success_count,
                "llm_enhanced_count": llm_enhanced_count,
                "fallback_count": fallback_count,
                "use_llm": self.use_llm,
                "parallel": False
            })
        
        logger.info(
            f"增强完成 {success_count}/{len(chunks)} （LLM: {llm_enhanced_count}, 回退: {fallback_count}）"
        )
        
        return enriched_chunks
    
    def _rule_based_enrich(self, text: str) -> Dict[str, Any]:
        """
        使用规则启发式抽取元数据。

        参数:
            text: chunk正文内容

        返回:
            dict, 包含title, summary, tags

        异常:
            TypeError 若text为None
        """
        if text is None:
            raise TypeError("Chunk text cannot be None")
        
        # 从首个标题或首行抽取title
        title = self._extract_title(text)
        
        # 首N句生成summary摘要
        summary = self._extract_summary(text)
        
        # 从通用模式提取标签
        tags = self._extract_tags(text)
        
        return {
            'title': title,
            'summary': summary,
            'tags': tags
        }
    
    def _extract_title(self, text: str) -> str:
        """
        用启发式方法从文本中抽取标题。

        查找优先级：
            1. markdown标题（# Title）
            2. 首行够短且像标题
            3. 首个句子
            4. 前N个字符（如前面均不可用）

        参数:
            text: 文本内容

        返回: string
        """
        if not text:
            return "Untitled"
        
        # 优先判断markdown标题
        heading_match = re.match(r'^#{1,6}\s+(.+)$', text, re.MULTILINE)
        if heading_match:
            return heading_match.group(1).strip()
        
        # 首行逻辑:够短且非标点符号结尾
        first_line = text.split('\n')[0].strip()
        if first_line and len(first_line) <= 100 and not first_line.endswith(('.', ',', ';')):
            return first_line
        
        # 取首句，去掉末尾标点
        sentences = re.split(r'[.!?]\s+', text)
        if sentences and sentences[0]:
            title = sentences[0].strip()
            title = re.sub(r'[.!?]+$', '', title)
            if len(title) <= 150:
                return title
            return title[:147] + "..."
        
        # 最后保底，前100个字符
        return text[:100].strip() + ("..." if len(text) > 100 else "")
    
    def _extract_summary(self, text: str, max_sentences: int = 3) -> str:
        """
        用正文前N句生成简要摘要。

        参数:
            text: 文本内容
            max_sentences: 最大句子数

        返回: string
        """
        if not text:
            return ""
        
        # 句子分割
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # 取前N句
        summary_sentences = sentences[:max_sentences]
        summary = ' '.join(summary_sentences).strip()
        
        # 长度限制
        if len(summary) > 500:
            summary = summary[:497] + "..."
        
        return summary
    
    def _extract_tags(self, text: str, max_tags: int = 10) -> List[str]:
        """
        通过关键字提取启发式生成标签。

        参数:
            text: 文本内容
            max_tags: 标签最大数量

        返回: 标签字符串列表
        """
        if not text:
            return []
        
        tags = set()
        
        # 匹配大写开头单词，疑似专有名词
        capitalized = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
        tags.update(capitalized[:5])
        
        # 提取代码标识符（camelCase, snake_case）
        identifiers = re.findall(r'\b[a-z]+(?:[A-Z][a-z]*)+\b|\b[a-z]+_[a-z_]+\b', text)
        tags.update(identifiers[:5])
        
        # markdown格式关键词加粗/斜体
        markdown_keywords = re.findall(r'\*\*(.+?)\*\*|\*(.+?)\*|__(.+?)__|_(.+?)_', text)
        for match in markdown_keywords[:5]:
            for group in match:
                if group:
                    tags.add(group.strip())
        
        # 转化为有序list
        tag_list = sorted(list(tags))[:max_tags]
        
        return tag_list
    
    def _llm_enrich(
        self,
        text: str,
        trace: Optional[TraceContext] = None
    ) -> Optional[Dict[str, Any]]:
        """
        通过LLM增强元数据。

        参数：
            text: chunk文本
            trace: 跟踪上下文

        返回:
            dict, 包含title, summary, tags（如失败返回None）
        """
        if not self.llm:
            return None
        
        try:
            # 加载prompt模版
            prompt = self._load_prompt()
            
            # 插入chunk文本，限制最大字符
            formatted_prompt = prompt.replace("{chunk_text}", text[:2000])
            
            # 调用LLM
            messages = [Message(role="user", content=formatted_prompt)]
            response = self.llm.chat(messages)
            
            if not response:
                logger.warning("LLM返回空结果（元数据增强）")
                return None
            
            # 兼容ChatResponse/string响应
            response_text = response
            if hasattr(response, 'content'):
                response_text = response.content
            elif hasattr(response, 'text'):
                response_text = response.text
            elif not isinstance(response, str):
                response_text = str(response)
            
            # 解析并返还结构化元数据
            metadata = self._parse_llm_response(response_text)
            
            if trace:
                trace.record_stage("llm_enrich", {
                    "success": True,
                    "response_length": len(response_text)
                })
            
            return metadata
            
        except Exception as e:
            logger.warning(f"LLM增强失败: {e}")
            if trace:
                trace.record_stage("llm_enrich", {
                    "success": False,
                    "error": str(e)
                })
            return None
    
    def _load_prompt(self) -> str:
        """
        从文件加载prompt模板。

        返回:
            prompt字符串

        异常:
            FileNotFoundError 若找不到prompt文件
        """
        if self._prompt_template is not None:
            return self._prompt_template
        
        prompt_path = Path(self._prompt_path)
        if not prompt_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {self._prompt_path}")
        
        self._prompt_template = prompt_path.read_text(encoding='utf-8')
        logger.info(f"加载元数据增强prompt: {self._prompt_path}")
        
        return self._prompt_template
    
    def _parse_llm_response(self, response: str) -> Dict[str, Any]:
        """
        解析LLM响应为结构化元数据。

        要求响应格式:
            Title: <title>
            Summary: <summary>
            Tags: <tag1>, <tag2>, <tag3>

        参数:
            response: LLM响应文本

        返回:
            dict 包含title, summary, tags
        """
        metadata = {
            'title': '',
            'summary': '',
            'tags': []
        }
        
        # 提取标题
        title_match = re.search(r'Title:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
        if title_match:
            metadata['title'] = title_match.group(1).strip()
        
        # 提取摘要
        summary_match = re.search(r'Summary:\s*(.+?)(?:\n(?:Tags:|$))', response, re.IGNORECASE | re.DOTALL)
        if summary_match:
            metadata['summary'] = summary_match.group(1).strip()
        
        # 提取标签
        tags_match = re.search(r'Tags:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
        if tags_match:
            tags_text = tags_match.group(1).strip()
            # 按逗号分割
            tags = [tag.strip() for tag in tags_text.split(',') if tag.strip()]
            metadata['tags'] = tags
        
        # 校验：空标题/摘要给默认
        if not metadata['title']:
            metadata['title'] = 'Untitled'
        if not metadata['summary']:
            metadata['summary'] = response[:500]  # 直接截取响应内容
        
        return metadata
