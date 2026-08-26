"""Chunk refinement transform: rule-based cleaning + optional LLM enhancement."""

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple

from src.core.settings import Settings, resolve_path
from src.core.types import Chunk
from src.core.trace.trace_context import TraceContext
from src.ingestion.transform.base_transform import BaseTransform
from src.libs.llm.llm_factory import LLMFactory
from src.libs.llm.base_llm import BaseLLM, Message
from src.observability.logger import get_logger

logger = get_logger(__name__)

# LLM调用时默认的最大并发线程数
DEFAULT_MAX_WORKERS = 5

class ChunkRefiner(BaseTransform):
    """
    块细化器：通过基于规则的清理和可选的LLM增强实现文本细化。

    处理流程：
        1. 基于规则的细化：移除噪声（空白、页眉/页脚、HTML）
        2. （可选）LLM细化：智能内容提升
        3. LLM失败时，优雅地回退到规则结果

    配置项（见settings.yaml）:
        - ingestion.chunk_refiner.use_llm: bool - 是否启用LLM增强
        - ingestion.chunk_refiner.prompt_path: str - 自定义Prompt文件路径

    设计原则：
        - 优雅降级：LLM报错不会阻塞整体流程
        - 原子处理：每个chunk独立处理
        - 可观测：在metadata记录refined_by
    """

    def __init__(
        self,
        settings: Settings,
        llm: Optional[BaseLLM] = None,
        prompt_path: Optional[str] = None
    ):
        """
        初始化ChunkRefiner。

        参数:
            settings: 全局配置
            llm: 可选的LLM实例（用于测试；若None则自动创建）
            prompt_path: 可选的自定义prompt文件路径
        """
        self.settings = settings
        self._llm = llm
        self._prompt_template: Optional[str] = None
        self._prompt_path = prompt_path or str(resolve_path("config/prompts/chunk_refinement.txt"))

        # 判断是否启用LLM
        self.use_llm = getattr(
            getattr(settings, 'ingestion', None),
            'chunk_refiner',
            {}
        ).get('use_llm', False) if hasattr(settings, 'ingestion') else False

    @property
    def llm(self) -> Optional[BaseLLM]:
        """
        懒加载LLM实例。
        """
        if self.use_llm and self._llm is None:
            try:
                self._llm = LLMFactory.create(self.settings)
                logger.info("LLM initialized for chunk refinement")
            except Exception as e:
                logger.warning(f"Failed to initialize LLM: {e}. Falling back to rule-based only.")
                self.use_llm = False
        return self._llm

    def transform(
        self,
        chunks: List[Chunk],
        trace: Optional[TraceContext] = None
    ) -> List[Chunk]:
        """
        块的细化管道。
        
        参数:
            chunks: 待细化的Chunk列表
            trace: 可选trace上下文
            
        返回:
            细化后的Chunk列表（与输入长度一致）
        """
        if not chunks:
            return []

        # 启用LLM时，并行细化
        if self.use_llm and self.llm:
            return self._transform_parallel(chunks, trace)
        else:
            return self._transform_sequential(chunks, trace)

    def _refine_single_chunk(
        self, 
        chunk: Chunk, 
        trace: Optional[TraceContext] = None
    ) -> Tuple[Chunk, str, Optional[str]]:
        """
        单个Chunk细化（线程安全）。

        参数:
            chunk: 待细化的Chunk
            trace: 可选trace上下文

        返回:
            (细化后的Chunk, refined_by类型, 错误信息)
        """
        try:
            # 步骤1：基于规则的清理
            rule_refined_text = self._rule_based_refine(chunk.text)

            # 步骤2：可选LLM细化
            if self.use_llm and self.llm:
                llm_refined_text = self._llm_refine(rule_refined_text, trace)

                if llm_refined_text:
                    refined_text = llm_refined_text
                    refined_by = "llm"
                else:
                    refined_text = rule_refined_text
                    refined_by = "rule"
            else:
                refined_text = rule_refined_text
                refined_by = "rule"

            refined_chunk = Chunk(
                id=chunk.id,
                text=refined_text,
                metadata={
                    **(chunk.metadata or {}),
                    'refined_by': refined_by
                },
                source_ref=chunk.source_ref
            )
            return (refined_chunk, refined_by, None)

        except Exception as e:
            logger.error(f"Failed to refine chunk {chunk.id}: {e}")
            return (chunk, "error", str(e))

    def _transform_parallel(
        self, 
        chunks: List[Chunk], 
        trace: Optional[TraceContext] = None
    ) -> List[Chunk]:
        """
        并行处理Chunk列表，使用ThreadPoolExecutor。
        """
        max_workers = min(DEFAULT_MAX_WORKERS, len(chunks))
        refined_chunks = [None] * len(chunks)
        llm_enhanced_count = 0  # LLM增强数量
        fallback_count = 0      # 回退到规则数量

        logger.debug(f"Processing {len(chunks)} chunks in parallel (max_workers={max_workers})")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_idx = {
                executor.submit(self._refine_single_chunk, chunk, trace): idx
                for idx, chunk in enumerate(chunks)
            }

            # 收集结果
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    refined_chunk, refined_by, error = future.result()
                    refined_chunks[idx] = refined_chunk

                    if refined_by == "llm":
                        llm_enhanced_count += 1
                    elif refined_by == "rule" and error is None:
                        fallback_count += 1
                except Exception as e:
                    logger.error(f"Unexpected error in parallel refinement: {e}")
                    refined_chunks[idx] = chunks[idx]

        success_count = sum(1 for c in refined_chunks if c is not None)

        if trace:
            trace.record_stage("chunk_refiner", {
                "total_chunks": len(chunks),
                "success_count": success_count,
                "llm_enhanced_count": llm_enhanced_count,
                "fallback_count": fallback_count,
                "use_llm": self.use_llm,
                "parallel": True,
                "max_workers": max_workers
            })

        logger.info(
            f"Refined {success_count}/{len(chunks)} chunks "
            f"(LLM: {llm_enhanced_count}, fallback: {fallback_count})"
        )

        return refined_chunks

    def _transform_sequential(
        self, 
        chunks: List[Chunk], 
        trace: Optional[TraceContext] = None
    ) -> List[Chunk]:
        """
        顺序处理Chunk列表（禁用LLM时回退）。
        """
        refined_chunks = []
        success_count = 0
        llm_enhanced_count = 0
        fallback_count = 0

        for chunk in chunks:
            try:
                # 步骤1：始终执行规则清理
                rule_refined_text = self._rule_based_refine(chunk.text)

                # 步骤2：可选LLM增强
                if self.use_llm and self.llm:
                    llm_refined_text = self._llm_refine(rule_refined_text, trace)

                    if llm_refined_text:
                        # LLM细化成功
                        refined_text = llm_refined_text
                        refined_by = "llm"
                        llm_enhanced_count += 1
                    else:
                        # LLM失败，回退到规则
                        refined_text = rule_refined_text
                        refined_by = "rule"
                        fallback_count += 1
                        if chunk.metadata:
                            chunk.metadata['refine_fallback_reason'] = "llm_failed"
                else:
                    # 未启用LLM，使用规则清理
                    refined_text = rule_refined_text
                    refined_by = "rule"

                # 构造细化后的Chunk
                refined_chunk = Chunk(
                    id=chunk.id,
                    text=refined_text,
                    metadata={
                        **(chunk.metadata or {}),
                        'refined_by': refined_by
                    },
                    source_ref=chunk.source_ref
                )
                refined_chunks.append(refined_chunk)
                success_count += 1

            except Exception as e:
                # 原子失败：日志 & 保留原始
                logger.error(f"Failed to refine chunk {chunk.id}: {e}")
                refined_chunks.append(chunk)

        # 记录trace
        if trace:
            trace.record_stage("chunk_refiner", {
                "total_chunks": len(chunks),
                "success_count": success_count,
                "llm_enhanced_count": llm_enhanced_count,
                "fallback_count": fallback_count,
                "use_llm": self.use_llm,
                "parallel": False
            })

        logger.info(
            f"Refined {success_count}/{len(chunks)} chunks "
            f"(LLM: {llm_enhanced_count}, fallback: {fallback_count})"
        )

        return refined_chunks

    def _rule_based_refine(self, text: str) -> str:
        """
        基于规则的文本清理。

        清理步骤：
            1. 移除页眉/页脚（分割线+元信息）
            2. 移除HTML注释
            3. 移除HTML标签（保留内容）
            4. 规范过多的空白符
            5. 保留代码块和Markdown格式

        参数:
            text: 原始chunk文本

        返回:
            清理后的文本
        """
        if not text:
            return text

        # 仅含空白直接返回
        if not text.strip():
            return ""

        # 保留代码块（先提取，最后还原）
        code_blocks = []
        code_block_pattern = r'```[\s\S]*?```'

        def extract_code_block(match):
            code_blocks.append(match.group(0))
            return f"__CODE_BLOCK_{len(code_blocks)-1}__"

        text = re.sub(code_block_pattern, extract_code_block, text)

        # 1. 移除含页码/页脚内容的分隔线
        # 如 ────────────────，后跟: Page XX, Footer 等
        text = re.sub(
            r'─{10,}.*?(?:Page \d+|Footer|Section \d+|©|Confidential).*?─{10,}',
            '',
            text,
            flags=re.IGNORECASE | re.DOTALL
        )
        text = re.sub(r'─{10,}', '', text)  # 移除剩余分隔线

        # 2. 移除HTML注释
        text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)

        # 3. 移除HTML标签（仅保留内容）
        text = re.sub(r'<[^>]+>', '', text)

        # 4. 空白规范化
        # - 连续多个空格合并为单个
        text = re.sub(r' {2,}', ' ', text)

        # - 连续3个及以上换行归并为2个
        text = re.sub(r'\n{3,}', '\n\n', text)

        # 5. 行末多余空白去除
        lines = text.split('\n')
        lines = [line.rstrip() for line in lines]
        text = '\n'.join(lines)

        # 6. 还原代码块
        for i, code_block in enumerate(code_blocks):
            text = text.replace(f"__CODE_BLOCK_{i}__", code_block)

        # 最终整体去首尾空白
        text = text.strip()
        return text

    def _llm_refine(
        self,
        text: str,
        trace: Optional[TraceContext] = None
    ) -> Optional[str]:
        """
        LLM智能细化。

        参数:
            text: 经过规则清理的文本
            trace: 可选trace上下文

        返回:
            LLM细化结果文本（失败则返回None）
        """
        if not text or not text.strip():
            return text

        try:
            # 读取Prompt模板
            prompt_template = self._load_prompt()
            if not prompt_template:
                logger.warning("Prompt template not found, skipping LLM refinement")
                return None

            # 检查占位符
            if '{text}' not in prompt_template:
                logger.error("Prompt template missing {text} placeholder")
                return None

            prompt = prompt_template.replace('{text}', text)

            # 以Message对象方式调用LLM
            messages = [Message(role="user", content=prompt)]
            response = self.llm.chat(messages, trace=trace)

            # 解包LLM返回
            if isinstance(response, str):
                refined_text = response
            else:
                # 返回为ChatResponse对象
                refined_text = response.content

            if refined_text and refined_text.strip():
                return refined_text.strip()
            else:
                logger.warning("LLM returned empty result")
                return None

        except Exception as e:
            logger.warning(f"LLM refinement failed: {e}")
            return None

    def _load_prompt(self) -> Optional[str]:
        """
        从文件加载Prompt模板。

        返回:
            Prompt模板字符串，若文件不存在则返回None
        """
        if self._prompt_template is not None:
            return self._prompt_template

        try:
            prompt_path = Path(self._prompt_path)
            if not prompt_path.exists():
                logger.warning(f"Prompt file not found: {self._prompt_path}")
                return None

            self._prompt_template = prompt_path.read_text(encoding='utf-8')
            logger.debug(f"Loaded prompt template from {self._prompt_path}")
            return self._prompt_template

        except Exception as e:
            logger.error(f"Failed to load prompt template: {e}")
            return None
