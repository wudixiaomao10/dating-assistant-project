"""书籍向量索引构建服务（RAG 插件门面）。

建库委托给 ``emotion.rag_plugins`` 中当前激活的插件。
"""

from __future__ import annotations

from typing import Any

from emotion.rag_plugins import get_rag_plugin


def build_indexes(book_name: str | None = None) -> dict[str, Any]:
    """对外的建索引入口：委托当前 RAG 插件。"""
    return get_rag_plugin().build_indexes(book_name=book_name)
