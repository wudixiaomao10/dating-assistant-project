"""约会规划 Agent 流式执行封装，供统一编排层调用。"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from langgraph.types import Command

from agent.graph import builder
from api.schemas import StreamRunRequest
from api.sse import extract_interrupt_value
from core.memory.checkpointer import create_checkpointer

_date_graph = builder.compile(checkpointer=create_checkpointer())


def _config(thread_id: str, user_id: str | None = None) -> dict[str, Any]:
    """构造 LangGraph 运行 config。"""
    configurable: dict[str, Any] = {"thread_id": thread_id}
    if user_id:
        configurable["user_id"] = user_id
    return {"configurable": configurable}


def public_values(thread_id: str) -> dict[str, Any]:
    """读取约会图当前 state 字段，供前端渲染方案卡片。"""
    try:
        state = _date_graph.get_state(_config(thread_id))
    except Exception:
        return {}
    return dict(state.values or {})


def stream_date_run(
    thread_id: str,
    *,
    user_id: str | None = None,
    input_payload: dict[str, Any] | None = None,
    resume: Any | None = None,
) -> Iterator[dict[str, Any]]:
    """流式运行约会图，产出统一 SSE 事件字典。

    事件类型：node / interrupt / final / error。
    """
    stream_input: Any = Command(resume=resume) if resume is not None else (input_payload or {})
    try:
        for chunk in _date_graph.stream(
            stream_input,
            config=_config(thread_id, user_id),
            stream_mode="updates",
        ):
            interrupt_value = extract_interrupt_value(chunk)
            if interrupt_value is not None:
                yield {
                    "type": "interrupt",
                    "value": interrupt_value,
                    "values": public_values(thread_id),
                    "interrupted": True,
                }
                return

            if not isinstance(chunk, dict):
                continue
            for name in chunk:
                if not name.startswith("__"):
                    yield {"type": "node", "name": name}

        yield {
            "type": "final",
            "values": public_values(thread_id),
            "interrupted": False,
        }
    except Exception as exc:
        yield {"type": "error", "message": str(exc)}


def stream_date_with_auto_seed(
    thread_id: str,
    user_message: str,
    *,
    user_id: str | None = None,
    seed_first_reply: bool = False,
) -> Iterator[dict[str, Any]]:
    """运行约会图；首次启动时可自动把用户首句注入第一个 HITL 回复。"""
    if seed_first_reply:
        for event in stream_date_run(thread_id, user_id=user_id, input_payload={}):
            if event.get("type") == "interrupt":
                for follow in stream_date_run(
                    thread_id,
                    user_id=user_id,
                    resume=user_message,
                ):
                    yield follow
                return
            yield event
        return

    for event in stream_date_run(thread_id, user_id=user_id, resume=user_message):
        yield event
