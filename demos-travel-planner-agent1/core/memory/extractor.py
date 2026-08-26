"""长期记忆抽取器（LLM 结构化输出）。

在会话结束或关键节点完成后，从状态/消息中抽取稳定偏好并写入 user_store。
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field

from core.llm import create_llm
from core.memory.user_store import UserMemoryItem, user_memory_store
from core.settings import settings

logger = logging.getLogger(__name__)


class ExtractedMemoryItem(BaseModel):
    """LLM 抽取出的单条长期记忆。"""

    key: str = Field(description="简短英文键，如 diet、atmosphere、budget")
    value: str = Field(description="中文描述，一句话概括用户偏好或稳定事实")


class ExtractedMemoryBatch(BaseModel):
    """LLM 抽取出的记忆批次。"""

    items: list[ExtractedMemoryItem] = Field(default_factory=list)


def _now_iso() -> str:
    """返回当前 UTC 时间的 ISO 字符串。"""
    return datetime.now(timezone.utc).isoformat()


def extract_memory_items(source: str, context_text: str) -> list[UserMemoryItem]:
    """调用 LLM 从上下文文本中抽取长期记忆项。"""
    if not settings.memory_enabled or not (context_text or "").strip():
        return []

    prompt = f"""你是用户长期记忆抽取器。请从以下会话/状态信息中，抽取值得跨会话长期记住的用户偏好或稳定事实。

只抽取可复用的信息，例如：
- 饮食忌口、氛围偏好、预算倾向、常去城市、交通习惯
- 关系状态、沟通风格、反复出现的困扰主题（情感咨询）

不要抽取：
- 一次性临时信息（如“这周六去西湖”）
- 模型生成的建议或搜索结果
- 无法确认属于用户本人的内容

只返回 JSON，格式：
{{"items": [{{"key": "diet", "value": "不吃辣"}}]}}

若没有值得记住的内容，返回 {{"items": []}}。

来源模块：{source}

上下文：
{context_text}
"""
    try:
        llm = create_llm(temperature=0)
        batch = llm.with_structured_output(ExtractedMemoryBatch).invoke(prompt)
    except Exception:
        logger.exception("长期记忆抽取失败 source=%s", source)
        return []

    results: list[UserMemoryItem] = []
    for item in batch.items:
        key = (item.key or "").strip()
        value = (item.value or "").strip()
        if not key or not value:
            continue
        results.append(
            UserMemoryItem(
                key=key,
                value=value,
                source=source,
                updated_at=_now_iso(),
            )
        )
    return results


def save_user_memories(user_id: str | None, items: list[UserMemoryItem]) -> None:
    """把抽取结果合并写入用户长期记忆。"""
    if not user_id or not items:
        return
    try:
        user_memory_store.merge_memories(user_id, items)
    except Exception:
        logger.exception("写入长期记忆失败 user_id=%s", user_id)


def extract_and_save_date_memories(user_id: str | None, state: dict[str, Any], agenda: str) -> None:
    """从约会规划最终状态抽取并保存长期记忆。"""
    if not user_id:
        return

    context = json.dumps(
        {
            "date_area": state.get("date_area"),
            "date_date": state.get("date_date"),
            "date_time_range": state.get("date_time_range"),
            "departure_address": state.get("departure_address"),
            "date_preferences": state.get("date_preferences"),
            "budget_search_terms": state.get("budget_search_terms"),
            "agenda_excerpt": (agenda or "")[:1200],
        },
        ensure_ascii=False,
    )
    items = extract_memory_items("date", context)
    save_user_memories(user_id, items)


def extract_and_save_emotion_memories(user_id: str | None, messages: list[BaseMessage]) -> None:
    """从情感咨询最近消息抽取并保存长期记忆。"""
    if not user_id or not messages:
        return

    lines: list[str] = []
    for message in messages[-settings.chat_memory_window_messages :]:
        role = getattr(message, "type", "unknown")
        content = str(getattr(message, "content", "") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    if not lines:
        return

    items = extract_memory_items("emotion", "\n".join(lines))
    save_user_memories(user_id, items)


def inject_user_memory(inputs: dict, config: dict | None = None) -> dict:
    """Runnable 前置步骤：向输入注入 user_memory 文本块。"""
    from langchain_core.runnables import RunnableConfig

    from core.memory.helpers import get_user_id, load_memory_prompt_block

    runnable_config: RunnableConfig = config or {}
    user_id = get_user_id(runnable_config)
    block = load_memory_prompt_block(user_id)
    values = dict(inputs)
    values["user_memory"] = block or "（暂无跨会话记忆）"
    return values
