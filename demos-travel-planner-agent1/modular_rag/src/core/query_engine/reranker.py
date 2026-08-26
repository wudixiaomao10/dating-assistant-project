"""Core layer Reranker orchestrating libs.reranker backends with fallback support.

本模块实现了 CoreReranker 类，主要功能如下：
1. 通过 RerankerFactory 集成 libs.reranker（LLM、CrossEncoder、None）后端
2. 当后端失败或超时时，提供优雅的回退机制
3. 在 RetrievalResult 与 reranker 输入/输出格式之间转换
4. 支持 TraceContext 以便可观测性

设计原则:
- 插拔式：使用 RerankerFactory 实例化所配置的后端
- 配置驱动：从 settings.yaml 读取 rerank 相关设置
- 优雅回退：后端失败时返回原始顺序
- 可观测性：集成 TraceContext 方便调试
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from src.core.types import RetrievalResult
from src.libs.reranker.base_reranker import BaseReranker, NoneReranker
from src.libs.reranker.reranker_factory import RerankerFactory

if TYPE_CHECKING:
    from src.core.settings import Settings

logger = logging.getLogger(__name__)


class RerankError(RuntimeError):
    """当重排序失败时抛出该异常."""
    # 当 rerank 失败时抛出该异常


@dataclass
class RerankConfig:
    """CoreReranker 配置类

    属性:
        enabled: 是否启用重排序
        top_k: 重排序后返回多少条结果
        timeout: 后端超时时间（秒）
        fallback_on_error: 是否在后端错误时返回原始顺序
    """
    enabled: bool = True
    top_k: int = 5
    timeout: float = 30.0
    fallback_on_error: bool = True


@dataclass
class RerankResult:
    """重排序操作的结果

    属性:
        results: 重排序后的 RetrievalResult 列表
        used_fallback: 是否因为后端失败采用回退
        fallback_reason: 采用回退的原因（仅在发生时）
        reranker_type: 所用重排序器类型（'llm', 'cross_encoder', 'none'）
        original_order: 重排前的原始结果（用于调试）
    """
    results: List[RetrievalResult] = field(default_factory=list)
    used_fallback: bool = False
    fallback_reason: Optional[str] = None
    reranker_type: str = "none"
    original_order: Optional[List[RetrievalResult]] = None


class CoreReranker:
    """核心层 Reranker，支持回退机制

    主要作用：
    1. 在 RetrievalResult 与 reranker dict 格式之间进行类型转换
    2. 后端失败时，优雅地回退
    3. 配置驱动的后端选择
    4. 集成 TraceContext，可观测调试

    设计原则：
    - 插拔式：通过 RerankerFactory 配置后端
    - 配置驱动：所有参数来自 settings
    - 回退：失败时返回原始顺序
    - 可观测性：TraceContext 支持

    示例:
        >>> from src.core.settings import load_settings
        >>> settings = load_settings("config/settings.yaml")
        >>> reranker = CoreReranker(settings)
        >>> results = [RetrievalResult(chunk_id="1", score=0.8, text="...", metadata={})]
        >>> reranked = reranker.rerank("query", results)
        >>> print(reranked.results)
    """

    def __init__(
        self,
        settings: Settings,
        reranker: Optional[BaseReranker] = None,
        config: Optional[RerankConfig] = None,
    ) -> None:
        """
        初始化 CoreReranker。

        参数:
            settings: 应用程序设置（含 rerank 配置）
            reranker: 可选，若为 None，则使用 RerankerFactory 新建
            config: 可选，重排序配置，若为 None 则从 settings 提取
        """
        self.settings = settings

        # 从 settings 中提取配置，或采用直接传入的 config
        if config is not None:
            self.config = config
        else:
            self.config = self._extract_config(settings)

        # 初始化 reranker 后端
        if reranker is not None:
            self._reranker = reranker
        elif not self.config.enabled:
            self._reranker = NoneReranker(settings=settings)
        else:
            try:
                self._reranker = RerankerFactory.create(settings)
            except Exception as e:
                logger.warning(f"Failed to create reranker, using NoneReranker: {e}")
                self._reranker = NoneReranker(settings=settings)

        # 记录用于结果报告的 reranker 类型
        self._reranker_type = self._get_reranker_type()

    def _extract_config(self, settings: Settings) -> RerankConfig:
        """从 settings 中提取 RerankConfig。

        参数:
            settings: 应用设置

        返回:
            从 settings 中提取的 RerankConfig
        """
        try:
            rerank_settings = settings.rerank
            return RerankConfig(
                enabled=bool(rerank_settings.enabled) if rerank_settings else False,
                top_k=int(rerank_settings.top_k) if rerank_settings and hasattr(rerank_settings, 'top_k') else 5,
                timeout=float(getattr(rerank_settings, 'timeout', 30.0)) if rerank_settings else 30.0,
                fallback_on_error=True,
            )
        except AttributeError:
            logger.warning("Missing rerank configuration, using defaults (disabled)")
            return RerankConfig(enabled=False)

    def _get_reranker_type(self) -> str:
        """获取当前 reranker 后端的类型

        返回:
            reranker 类型的字符串标识
        """
        class_name = self._reranker.__class__.__name__
        if "LLM" in class_name:
            return "llm"
        elif "CrossEncoder" in class_name:
            return "cross_encoder"
        elif "None" in class_name:
            return "none"
        else:
            return class_name.lower()

    def _results_to_candidates(self, results: List[RetrievalResult]) -> List[Dict[str, Any]]:
        """将 RetrievalResult 列表转换为 reranker 输入格式的候选项

        参数:
            results: RetrievalResult 对象列表

        返回:
            可用于 reranker 输入的 dict 列表
        """
        candidates = []
        for result in results:
            candidates.append({
                "id": result.chunk_id,
                "text": result.text,
                "score": result.score,
                "metadata": result.metadata.copy(),
            })
        return candidates

    def _candidates_to_results(
        self,
        candidates: List[Dict[str, Any]],
        original_results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """将 reranker 输出的候选项转换回 RetrievalResult

        参数:
            candidates: reranker 返回的候选项列表
            original_results: 原始 RetrievalResult 用于参照

        返回:
            按照 rerank 排序后的 RetrievalResult 列表
        """
        # 构建原始结果的查找表
        id_to_original = {r.chunk_id: r for r in original_results}

        results = []
        for candidate in candidates:
            chunk_id = candidate["id"]

            # 若在原始结果里，复制内容并更新 score
            if chunk_id in id_to_original:
                original = id_to_original[chunk_id]
                # 用 rerank_score 替换分数
                rerank_score = candidate.get("rerank_score", candidate.get("score", 0.0))
                results.append(RetrievalResult(
                    chunk_id=original.chunk_id,
                    score=rerank_score,
                    text=original.text,
                    metadata={
                        **original.metadata,
                        "original_score": original.score,      # 记录原来的得分
                        "rerank_score": rerank_score,         # rerank 后分数
                        "reranked": True,
                    },
                ))
            else:
                # 若候选项不在原始结果里，直接用候选项内容构造
                results.append(RetrievalResult(
                    chunk_id=chunk_id,
                    score=candidate.get("rerank_score", candidate.get("score", 0.0)),
                    text=candidate.get("text", ""),
                    metadata=candidate.get("metadata", {}),
                ))

        return results

    def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: Optional[int] = None,
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> RerankResult:
        """对检索结果进行重排序

        参数:
            query: 用户查询字符串
            results: 待重排的 RetrievalResult 列表
            top_k: 返回多少条结果，默认使用 config.top_k
            trace: 可选 TraceContext，用于链路观测
            **kwargs: 额外参数传递给底层 reranker

        返回:
            RerankResult, 包含排序结果和相关元数据
        """
        effective_top_k = top_k if top_k is not None else self.config.top_k

        # 若结果为空，直接返回
        if not results:
            return RerankResult(
                results=[],
                used_fallback=False,
                reranker_type=self._reranker_type,
            )

        # 若结果只有一个，也无需重排序
        if len(results) == 1:
            return RerankResult(
                results=results[:],
                used_fallback=False,
                reranker_type=self._reranker_type,
            )

        # 若未启用 rerank 或使用 NoneReranker, 则按原始顺序返回 top_k
        if not self.config.enabled or isinstance(self._reranker, NoneReranker):
            return RerankResult(
                results=results[:effective_top_k],
                used_fallback=False,
                reranker_type="none",
                original_order=results[:],
            )

        # 转换成 reranker 所需输入格式
        candidates = self._results_to_candidates(results)

        # 尝试调用后端重排序
        try:
            logger.debug(f"Reranking {len(candidates)} candidates with {self._reranker_type}")
            _t0 = time.monotonic()
            reranked_candidates = self._reranker.rerank(
                query=query,
                candidates=candidates,
                trace=trace,
                **kwargs,
            )
            _elapsed = (time.monotonic() - _t0) * 1000.0

            # 转回 RetrievalResult 对象
            reranked_results = self._candidates_to_results(reranked_candidates, results)

            # 截取 top_k
            final_results = reranked_results[:effective_top_k]

            logger.info(f"Reranking complete: {len(final_results)} results returned")

            # 若有 trace，则记录到 trace context
            if trace is not None:
                trace.record_stage("rerank", {
                    "method": self._reranker_type,
                    "provider": self._reranker_type,
                    "input_count": len(candidates),
                    "output_count": len(final_results),
                    "chunks": [
                        {
                            "chunk_id": r.chunk_id,
                            "score": round(r.score, 4),
                            "text": r.text or "",
                            "source": r.metadata.get("source_path", r.metadata.get("source", "")),
                        }
                        for r in final_results
                    ],
                }, elapsed_ms=_elapsed)

            return RerankResult(
                results=final_results,
                used_fallback=False,
                reranker_type=self._reranker_type,
                original_order=results[:],
            )

        except Exception as e:
            logger.warning(f"Reranking failed, using fallback: {e}")

            if self.config.fallback_on_error:
                # 回退：返回原始顺序并打标记
                fallback_results = []
                for result in results[:effective_top_k]:
                    fallback_results.append(RetrievalResult(
                        chunk_id=result.chunk_id,
                        score=result.score,
                        text=result.text,
                        metadata={
                            **result.metadata,
                            "reranked": False,
                            "rerank_fallback": True,
                        },
                    ))

                return RerankResult(
                    results=fallback_results,
                    used_fallback=True,
                    fallback_reason=str(e),
                    reranker_type=self._reranker_type,
                    original_order=results[:],
                )
            else:
                raise RerankError(f"Reranking failed and fallback disabled: {e}") from e

    @property
    def reranker_type(self) -> str:
        """获取当前 rerank 后端类型"""
        return self._reranker_type

    @property
    def is_enabled(self) -> bool:
        """判断是否启用 rerank"""
        return self.config.enabled and not isinstance(self._reranker, NoneReranker)


def create_core_reranker(
    settings: Settings,
    reranker: Optional[BaseReranker] = None,
) -> CoreReranker:
    """工厂方法，创建 CoreReranker 实例

    参数:
        settings: 应用设置
        reranker: 可选，覆写后端

    返回:
        配置好的 CoreReranker 实例
    """
    return CoreReranker(settings=settings, reranker=reranker)
