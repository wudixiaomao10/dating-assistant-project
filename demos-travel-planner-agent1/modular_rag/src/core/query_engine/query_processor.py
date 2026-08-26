"""Query Processor for preprocessing user queries.

本模块用于用户查询的预处理，包括：
- 使用基于规则的分词方式提取关键词
- 对中英文停用词进行过滤
- 从查询语法中解析过滤器（如 "collection:docs"）
- 查询标准化与清洗

设计原则:
- 首选规则驱动：采用简单且可预测的规则，确保可靠性
- 语言感知：同时支持中文和英文查询
- 可扩展性：未来易于加入同义词扩展或 LLM 处理
- 配置驱动：停用词和模式均可通过配置调整
"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Pattern, Set

import jieba

from src.core.types import ProcessedQuery


# 中文停用词（默认）
CHINESE_STOPWORDS: Set[str] = {
    # 疑问词
    "如何", "怎么", "怎样", "什么", "哪个", "哪些", "为什么", "为何",
    "谁", "多少", "几", "是否", "能否", "可否",
    # 助词
    "的", "地", "得", "了", "着", "过", "吗", "呢", "吧", "啊", "呀",
    # 介词/连词
    "在", "于", "和", "与", "或", "及", "并", "而", "但", "但是",
    "因为", "所以", "如果", "那么", "虽然", "然而",
    # 代词
    "我", "你", "他", "她", "它", "我们", "你们", "他们", "这", "那",
    "这个", "那个", "这些", "那些", "这里", "那里",
    # 副词
    "很", "非常", "特别", "更", "最", "都", "也", "还", "又", "再",
    "已", "已经", "正在", "将", "会", "能", "可以", "应该", "必须",
    # 动词(通用)
    "是", "有", "做", "进行", "使用", "通过",
    # 量词
    "个", "种", "类",
    # 标点等
    "？", "。", "！", "，", "、",
}

# 英文停用词（默认）
ENGLISH_STOPWORDS: Set[str] = {
    # Articles 冠词
    "a", "an", "the",
    # Prepositions 介词
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "into", "about", "through", "between", "after", "before",
    # Conjunctions 连词
    "and", "or", "but", "if", "then", "because", "while", "although",
    # Pronouns 代词
    "i", "you", "he", "she", "it", "we", "they", "this", "that",
    "these", "those", "what", "which", "who", "whom", "whose",
    # Auxiliary verbs 助动词
    "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "must", "can",
    # Common verbs 常用动词
    "get", "use", "make",
    # Question words 疑问词
    "how", "why", "when", "where",
    # Others 其它
    "not", "no", "yes", "so", "very", "just", "also", "too",
}

# 合并后的默认停用词集合
DEFAULT_STOPWORDS: Set[str] = CHINESE_STOPWORDS | ENGLISH_STOPWORDS

# 查询中筛选语法的正则模式: key:value
FILTER_PATTERN: Pattern = re.compile(r'(\w+):([^\s]+)')


@dataclass
class QueryProcessorConfig:
    """QueryProcessor 配置类。

    属性说明:
        stopwords: 停用词集合
        min_keyword_length: 关键词最短长度
        max_keywords: 最多提取关键词数量
        enable_filter_parsing: 是否解析过滤器语法
    """
    stopwords: Set[str] = field(default_factory=lambda: DEFAULT_STOPWORDS.copy())
    min_keyword_length: int = 1
    max_keywords: int = 20
    enable_filter_parsing: bool = True


class QueryProcessor:
    """用户查询预处理器。

    用于解析关键词、过滤停用词、解析过滤器语法，
    以便 Dense 和 Sparse 检索器后续处理。

    示例:
        >>> processor = QueryProcessor()
        >>> result = processor.process("如何配置 Azure OpenAI？")
        >>> print(result.keywords)
        ['配置', 'Azure', 'OpenAI']
    """

    def __init__(self, config: Optional[QueryProcessorConfig] = None):
        """初始化 QueryProcessor

        参数:
            config: 可选配置对象，若未传则使用默认配置。
        """
        self.config = config or QueryProcessorConfig()

    def process(self, query: str) -> ProcessedQuery:
        """处理用户查询为结构化格式。

        参数:
            query: 原始用户查询字符串

        返回:
            包含关键词和过滤器信息的 ProcessedQuery
        """
        if not query or not query.strip():
            return ProcessedQuery(
                original_query=query or "",
                keywords=[],
                filters={}
            )

        # 规范化查询字符串
        normalized = self._normalize(query)

        # 提取过滤器语法（如 "collection:docs"）
        filters, query_without_filters = self._extract_filters(normalized)

        # 分词提取关键词
        tokens = self._tokenize(query_without_filters)

        # 过滤停用词并应用长度等约束
        keywords = self._filter_keywords(tokens)

        return ProcessedQuery(
            original_query=query,
            keywords=keywords,
            filters=filters
        )

    def _normalize(self, query: str) -> str:
        """规范化查询字符串。

        - 去除多余空白字符
        - unicode 标准化
        - 转为一致格式

        参数:
            query: 原始查询字符串

        返回:
            规范化后的查询字符串
        """
        # 去除并规范化空白符
        normalized = " ".join(query.split())
        return normalized

    def _extract_filters(self, query: str) -> tuple[Dict[str, Any], str]:
        """从查询字符串中提取筛选语法。

        支持的语法示例: "collection:api-docs keyword1 keyword2"

        参数:
            query: 规范化后的查询字符串

        返回:
            (过滤器字典, 去除过滤语法后的查询)
        """
        if not self.config.enable_filter_parsing:
            return {}, query

        filters: Dict[str, Any] = {}

        # 找到所有筛选器模式
        matches = FILTER_PATTERN.findall(query)
        for key, value in matches:
            # 支持常见筛选键
            key_lower = key.lower()
            if key_lower in ("collection", "col", "c"):
                filters["collection"] = value
            elif key_lower in ("type", "doc_type", "t"):
                filters["doc_type"] = value
            elif key_lower in ("source", "src", "s"):
                filters["source_path"] = value
            elif key_lower in ("tag", "tags"):
                # 标签可用逗号分隔
                if "tags" not in filters:
                    filters["tags"] = []
                filters["tags"].extend(value.split(","))
            else:
                # 其它通用筛选
                filters[key] = value

        # 从查询中去除筛选语法
        query_without_filters = FILTER_PATTERN.sub("", query).strip()
        query_without_filters = " ".join(query_without_filters.split())

        return filters, query_without_filters

    def _tokenize(self, text: str) -> List[str]:
        """将文本分词为词项。

        使用 jieba 进行中文分词，确保与索引端分词器（SparseEncoder）一致，
        以适配 BM25 检索。英文部分 jieba 会保留原样不做拆分。

        参数:
            text: 待分词文本

        返回:
            词（token）列表
        """
        tokens: List[str] = []

        # jieba 分词，兼容中文与英文
        raw_tokens = jieba.lcut(text)

        for token in raw_tokens:
            token = token.strip()
            if not token:
                continue
            # 跳过全为标点或空白的 token
            if re.fullmatch(r'[\s\W]+', token, re.UNICODE):
                continue
            tokens.append(token)

        return tokens

    def _filter_keywords(self, tokens: List[str]) -> List[str]:
        """过滤 token 列表以获得有效关键词。

        - 去除停用词
        - 应用最小长度约束
        - 保持原顺序且去重（不区分大小写）
        - 限制最大关键词数量

        参数:
            tokens: token 列表

        返回:
            过滤后的关键词列表
        """
        seen: Set[str] = set()
        keywords: List[str] = []

        for token in tokens:
            # 统一比较用小写
            token_lower = token.lower()

            # 跳过已出现过的（不区分大小写）
            if token_lower in seen:
                continue

            # 跳过停用词（原始和小写都检查）
            if token in self.config.stopwords or token_lower in self.config.stopwords:
                continue

            # 跳过过短的词
            if len(token) < self.config.min_keyword_length:
                continue

            # 添加关键词（保留原始大小写）
            seen.add(token_lower)
            keywords.append(token)

            # 达到最大数量即停止
            if len(keywords) >= self.config.max_keywords:
                break

        return keywords

    def add_stopwords(self, words: Set[str]) -> None:
        """添加停用词到集合。

        参数:
            words: 要添加的停用词集合
        """
        self.config.stopwords.update(words)

    def remove_stopwords(self, words: Set[str]) -> None:
        """从停用词集合中移除指定词。

        参数:
            words: 要移除的停用词集合
        """
        self.config.stopwords -= words


def create_query_processor(
    stopwords: Optional[Set[str]] = None,
    min_keyword_length: int = 1,
    max_keywords: int = 20,
    enable_filter_parsing: bool = True
) -> QueryProcessor:
    """QueryProcessor 工厂函数。

    参数:
        stopwords: 自定义停用词集合，None 时用默认集合
        min_keyword_length: 关键词最小长度
        max_keywords: 最多提取关键词数
        enable_filter_parsing: 是否解析过滤器语法

    返回:
        配置好的 QueryProcessor 实例
    """
    config = QueryProcessorConfig(
        stopwords=stopwords if stopwords is not None else DEFAULT_STOPWORDS.copy(),
        min_keyword_length=min_keyword_length,
        max_keywords=max_keywords,
        enable_filter_parsing=enable_filter_parsing
    )
    return QueryProcessor(config)
