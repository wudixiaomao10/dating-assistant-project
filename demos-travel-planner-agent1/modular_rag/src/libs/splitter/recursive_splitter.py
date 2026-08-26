"""基于 LangChain 的递归分割器实现。

本模块提供一种递归字符级文本分割策略，
能够在切分时尽量保留文档结构（如标题、代码块），
并以层级方式维持语义连贯性。
"""

from __future__ import annotations

from typing import Any, List, Optional

# 尝试导入 LangChain 的 RecursiveCharacterTextSplitter。若未安装则为 None（优雅降级）
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    RecursiveCharacterTextSplitter = None  # type: ignore[misc, assignment]

from src.libs.splitter.base_splitter import BaseSplitter


class RecursiveSplitter(BaseSplitter):
    """递归式字符文本分割器。

    本分割器基于 LangChain 的 RecursiveCharacterTextSplitter，
    按不同分隔符顺序（如段落、句子、单词）切分文本，
    同时尽量尊重 Markdown 的结构要素（如标题、代码块）。

    设计原则：
    - 插拔式：实现 BaseSplitter 接口，便于工厂实例化。
    - 配置驱动：从 settings 读取 chunk_size 和 chunk_overlap。
    - 失败早抛：未安装 langchain-text-splitters 时立即报错。
    - 优雅降级：输入参数校验，错误提示清晰。
    
    属性:
        chunk_size: 单个分块的最大字符数。
        chunk_overlap: 各分块之间的重叠字符数。
        separators: 依次尝试使用的分隔符（默认为 Markdown 友好型）。
    
    异常:
        ImportError: 若未安装 langchain-text-splitters 包。
    """

    # 默认分隔符列表，从更大块到更细粒度地递归切分
    DEFAULT_SEPARATORS = [
        "\n\n",  # 双换行；优先按自然段切分
        "\n",    # 单换行；次级分段
        ". ",    # 句号空格，句子结束
        "! ",
        "? ",
        "; ",
        ", ",
        " ",     # 空格
        "",      # 单字符兜底
    ]
    
    def __init__(
        self,
        settings: Any,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        separators: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> None:
        """
        初始化递归分割器。

        参数:
            settings: 应用配置对象，需包含 ingestion 配置。
            chunk_size: 可选，指定分块大小（默认读取 settings.ingestion.chunk_size）。
            chunk_overlap: 可选，指定重叠字符数（默认读取 settings.ingestion.chunk_overlap）。
            separators: 可选，自定义分隔符优先级列表（默认采用 DEFAULT_SEPARATORS）。
            **kwargs: 传递给 LangChain 分割器的其它参数。

        异常:
            ImportError: 没安装 langchain-text-splitters 时抛出。
            ValueError: chunk_size 或 chunk_overlap 非法时抛出。
        """
        # 检查依赖库是否可用
        if RecursiveCharacterTextSplitter is None:
            raise ImportError(
                "langchain-text-splitters is not installed. "
                "Install it with: pip install langchain-text-splitters"
            )
        
        self.settings = settings
        
        # 优先使用显式传参，否则读取配置
        try:
            ingestion_config = settings.ingestion
            self.chunk_size = chunk_size if chunk_size is not None else ingestion_config.chunk_size
            self.chunk_overlap = chunk_overlap if chunk_overlap is not None else ingestion_config.chunk_overlap
        except AttributeError as e:
            raise ValueError(
                "Missing ingestion configuration in settings. "
                "Expected settings.ingestion.chunk_size and settings.ingestion.chunk_overlap"
            ) from e
        
        # 校验 chunk_size 必须为正整数，且 chunk_overlap 合法
        if not isinstance(self.chunk_size, int) or self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be a positive integer, got: {self.chunk_size}")
        
        if not isinstance(self.chunk_overlap, int) or self.chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be a non-negative integer, got: {self.chunk_overlap}")
        
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than "
                f"chunk_size ({self.chunk_size})"
            )
        
        # 分隔符优先级: 显式传参优先，否则使用默认
        self.separators = separators if separators is not None else self.DEFAULT_SEPARATORS
        
        # 实例化 LangChain 的 RecursiveCharacterTextSplitter，传入参数
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,           # 使用内建 len 计算长度
            is_separator_regex=False,      # 分隔符作为字符串处理（不是正则表达式）
            **kwargs,
        )
    
    def split_text(
        self,
        text: str,
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[str]:
        """
        递归分割文本为多个块。

        本方法按定义好的分隔符优先级递归切分文本，
        尽量保持 Markdown 结构（如标题、代码块）。

        参数:
            text: 需分割的输入文本（必须为非空字符串）。
            trace: 可选，链路追踪对象（预留，未来扩展）。
            **kwargs: 其它参数（当前预留，未来扩展）。

        返回:
            分割后的文本块列表。每个块长度不超过 chunk_size，按原始顺序排列。

        异常:
            ValueError: 输入文本非法（空、类型不对）时抛出。
            RuntimeError: 分割过程出现未知异常时抛出。

        示例:
            >>> splitter = RecursiveSplitter(settings)
            >>> chunks = splitter.split_text("# Header\\n\\nParagraph 1.\\n\\nParagraph 2.")
            >>> len(chunks)
            1  # 若文本未超 chunk_size
        """
        # 输入校验（如空字符串提前报错）
        self.validate_text(text)
        
        try:
            # 调用 LangChain 的 splitter 进行递归分割
            chunks = self._splitter.split_text(text)
            
            # 针对极短或特殊文本（如空文本），LangChain 可能返回空列表，此处补救处理
            if not chunks:
                chunks = [text]
            
            # 校验分块结果（如每块长度、chunk 数量等）
            self.validate_chunks(chunks)
            
            return chunks
            
        except Exception as e:
            # 捕获底层异常，补充详细上下文便于排查
            raise RuntimeError(
                f"RecursiveSplitter failed to split text: {e}. "
                f"Text length: {len(text)}, chunk_size: {self.chunk_size}, "
                f"chunk_overlap: {self.chunk_overlap}"
            ) from e
