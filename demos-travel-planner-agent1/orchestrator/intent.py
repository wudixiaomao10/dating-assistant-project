"""意图识别：判断用户消息应交给哪个专业 Agent。"""

from __future__ import annotations

import re
from typing import Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from core.llm import create_llm

IntentType = Literal["date", "emotion", "direct"]

INTENT_LABELS: dict[IntentType, str] = {
    "date": "约会规划",
    "emotion": "情感咨询",
    "direct": "直接回复",
}

# 规则优先：口语化出行/游玩表达（如「想去海南三亚玩」）直接走约会规划，避免 LLM 误判。
_DATE_TRAVEL_PATTERN = re.compile(
    r"想去|去.{1,12}玩|去哪玩|出去玩|约会|行程|规划|安排一下|旅游|出游|旅行|游玩|打卡"
)

ROUTE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """你是约会助手的路由器。根据用户最新消息，选择最合适的处理方式。

只输出一个词：date / emotion / direct

输出 date 的情况：
- 用户想规划约会/出行行程、查天气/交通/餐厅/活动、安排见面地点和时间
- 用户说「帮我安排约会」「周末去哪玩」「想去三亚玩」「规划一下行程」等
- 只要提到具体目的地 + 玩/出行/约会，一律选 date

输出 emotion 的情况：
- 情感困扰、恋爱技巧、沟通策略、脱单、吸引力、聊天、邀约
- 分手挽回、关系判断、有毒关系、生成恋爱报告
- 用户问「她为什么不回我」「怎么开口约她」等

输出 direct 的情况：
- 简单寒暄、感谢、确认、问系统能力
- 与约会规划和情感咨询都无关的闲聊""",
        ),
        ("human", "{input}"),
    ]
)


def _rule_based_intent(message: str) -> IntentType | None:
    """用关键词/正则快速识别出行类意图，LLM 之前优先匹配。"""
    clean = message.strip()
    if not clean:
        return "direct"
    if _DATE_TRAVEL_PATTERN.search(clean):
        return "date"
    return None


def classify_intent(message: str) -> IntentType:
    """根据用户输入分类意图，返回 date / emotion / direct。"""
    clean = message.strip()
    if not clean:
        return "direct"

    ruled = _rule_based_intent(clean)
    if ruled is not None:
        return ruled

    chain = ROUTE_PROMPT | create_llm(temperature=0) | StrOutputParser()
    raw = str(chain.invoke({"input": clean})).strip().lower()
    if raw.startswith("date"):
        return "date"
    if raw.startswith("emotion"):
        return "emotion"
    return "direct"


def intent_label(intent: IntentType) -> str:
    """返回意图的中文展示标签。"""
    return INTENT_LABELS.get(intent, "直接回复")
