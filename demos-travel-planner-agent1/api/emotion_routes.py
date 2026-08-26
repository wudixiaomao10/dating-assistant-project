"""情感咨询相关的 HTTP 接口。

对外提供接口（前缀 /api/emotion）：
- POST /indexes/build                 构建/重建书籍向量索引
- POST /threads                       创建一个情感咨询会话
- GET  /threads                       列出当前用户的历史会话
- GET  /threads/{id}/messages         读取某会话历史消息（用于继续对话）
- POST /chat/stream                   流式对话（SSE），支持 RAG 检索与生成恋爱报告
- GET  /reports/{id}                  下载生成的恋爱报告 PDF

具体业务逻辑委托给 emotion.service 中的单例 emotion_service。
"""

from __future__ import annotations  # 启用延迟注解求值

from typing import Any  # 用于索引构建结果等动态 JSON 结构

from fastapi import APIRouter, Body, Depends, HTTPException, Query  # 路由分组与标准 HTTP 错误响应
from fastapi.responses import FileResponse, StreamingResponse  # 文件下载与 SSE 流式响应

from api.schemas import EmotionBuildRequest, EmotionChatRequest, EmotionCreateThreadRequest  # 情感模块请求体模型
from api.sse import sse  # 将事件字典格式化为 SSE 文本行
from core.auth.deps import AuthUser, get_optional_user, resolve_user_id  # JWT 优先解析 userId
from emotion.reports import find_report_file  # 按 report_id 查找已生成的 PDF 路径
from emotion.service import emotion_service  # 情感咨询业务单例（RAG、对话、记忆）


router = APIRouter(prefix="/api/emotion")  # 情感咨询路由组，所有接口以 /api/emotion 为前缀


@router.post("/indexes/build")  # HTTP POST：构建或重建情感书籍向量索引
def build_emotion_indexes(req: EmotionBuildRequest) -> dict[str, Any]:  # 路由处理函数：触发 Chroma 索引构建
    """构建书籍向量索引。出错时不抛异常，而是把错误信息包进结果返回给前端。"""
    try:  # 尝试调用 service 构建 Chroma 向量索引
        result = emotion_service.build_indexes(req.book_name)  # book_name 为 None 时索引全部书籍
    except Exception as exc:  # 捕获任意异常，避免 500 直接打断前端流程
        result = {"book_name": req.book_name or "*", "status": "error", "error": str(exc)}  # 包装成统一错误结构
    return {"result": result}  # 始终返回 200，由 result.status 区分成功/失败


@router.post("/threads")  # HTTP POST：创建新的情感咨询会话
def create_emotion_thread(
    req: EmotionCreateThreadRequest | None = Body(default=None),
    auth_user: AuthUser | None = Depends(get_optional_user),
) -> dict[str, str]:  # 路由处理函数：分配 threadId 并写入用户会话索引
    """创建一个情感咨询会话，返回 threadId；有 userId 时写入该用户的会话列表。"""
    body = req or EmotionCreateThreadRequest()
    effective_user_id = resolve_user_id(request_user_id=body.userId, auth_user=auth_user)
    return {"threadId": emotion_service.create_thread(effective_user_id)}


@router.get("/threads")  # HTTP GET：列出当前用户的历史会话
def list_emotion_threads(
    userId: str | None = Query(default=None),
    auth_user: AuthUser | None = Depends(get_optional_user),
) -> dict[str, Any]:
    """列出当前用户最近的情感咨询会话，便于前端继续历史对话。"""
    effective_user_id = resolve_user_id(request_user_id=userId, auth_user=auth_user)
    if not effective_user_id:
        raise HTTPException(status_code=400, detail="userId required")
    return {"userId": effective_user_id, "threads": emotion_service.list_threads(effective_user_id)}


@router.get("/threads/{thread_id}/messages")  # HTTP GET：读取某会话历史消息
def get_emotion_thread_messages(
    thread_id: str,
    userId: str | None = Query(default=None),
    auth_user: AuthUser | None = Depends(get_optional_user),
) -> dict[str, Any]:
    """读取指定会话的历史消息，供前端恢复聊天气泡后继续提问。"""
    if not thread_id:
        raise HTTPException(status_code=400, detail="threadId required")
    effective_user_id = resolve_user_id(request_user_id=userId, auth_user=auth_user)
    try:
        messages = emotion_service.get_messages(thread_id, user_id=effective_user_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"threadId": thread_id, "messages": messages}


@router.post("/chat/stream")  # HTTP POST：SSE 流式情感咨询对话
def stream_emotion_chat(
    req: EmotionChatRequest,
    auth_user: AuthUser | None = Depends(get_optional_user),
) -> StreamingResponse:  # 路由处理函数：RAG+LLM 流式输出
    """流式情感咨询对话：把 service 产出的事件逐条包成 SSE 发送给前端。"""
    if not req.threadId:  # threadId 为空无法关联 Redis 记忆
        raise HTTPException(status_code=400, detail="threadId required")  # 返回 400 提示前端
    effective_user_id = resolve_user_id(request_user_id=req.userId, auth_user=auth_user)

    def event_stream():  # 内嵌生成器：把 service 事件逐条转成 SSE 文本
        """把 emotion_service.stream_chat 产出的事件字典逐条转成 SSE。"""
        for event in emotion_service.stream_chat(
            req.threadId,
            req.message,
            user_id=effective_user_id,
        ):  # 迭代 RAG+LLM 流式事件
            yield sse(event)  # 每条事件包装为 data: {...}\n\n 格式

    return StreamingResponse(event_stream(), media_type="text/event-stream")  # 声明 SSE 媒体类型


@router.get("/reports/{report_id}")  # HTTP GET：按 id 下载恋爱报告 PDF
def download_emotion_report(report_id: str) -> FileResponse:  # 路由处理函数：查找磁盘 PDF 并以文件流返回
    """按 report_id 查找并下载对应的恋爱报告 PDF；找不到返回 404。"""
    path = find_report_file(report_id)  # 在报告目录中按 id 匹配 PDF 文件
    if path is None:  # 文件不存在或 id 无效
        raise HTTPException(status_code=404, detail="report not found")  # 返回 404
    return FileResponse(  # 以文件流形式响应，浏览器可触发下载
        path=str(path),  # 磁盘上的 PDF 绝对/相对路径
        media_type="application/pdf",  # MIME 类型告知客户端这是 PDF
        filename=path.name,  # Content-Disposition 中使用的下载文件名
    )
