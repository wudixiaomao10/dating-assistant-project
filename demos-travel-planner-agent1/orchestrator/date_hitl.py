"""约会规划 HITL 等待期间的用户回复分类。"""

from __future__ import annotations

import re
from typing import Literal

DateHitlReplyKind = Literal["supply", "side_question"]

# 用户在等待补充信息时发起的插问（非提供日期/时间）。
_QUESTION_PATTERN = re.compile(
    r"[?？]|吗|么|什么|哪里|哪儿|在哪|怎么|为什么|是不是|能不能|可不可以|知道|介绍|讲讲|说说"
)
# 用户正在补充结构化约会信息时的信号。
_TIME_PATTERN = re.compile(r"\d{1,2}:\d{2}")
_DATE_PATTERN = re.compile(
    r"今天|明天|后天|大后天|周[一二三四五六日天]|下[周月]|本[周月]|\d{1,2}月|\d{1,2}[日号]"
)


def classify_date_hitl_reply(message: str) -> DateHitlReplyKind:
    """判断 HITL 等待期间的用户消息是「补充信息」还是「临时插问」。

    - supply：用户在补充日期/时间/地点，应 resume 约会图。
    - side_question：用户在问问题（如「三亚湾在哪里」），应先直答再继续等待。
    """
    clean = message.strip()
    if not clean:
        return "supply"

    has_time = bool(_TIME_PATTERN.search(clean))
    has_date = bool(_DATE_PATTERN.search(clean))
    looks_like_question = bool(_QUESTION_PATTERN.search(clean))

    if has_time or has_date:
        return "supply"
    if looks_like_question:
        return "side_question"
    return "supply"


def coerce_interrupt_text(value: object | None) -> str:
    """把 LangGraph interrupt 值转为可展示的字符串。"""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict) and "prompt" in value:
        prompt = value.get("prompt")
        if isinstance(prompt, str):
            return prompt.strip()
    return str(value).strip()
