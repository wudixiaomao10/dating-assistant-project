"""情感咨询核心服务（RAG + 会话记忆 + 恋爱报告）。

这是情感咨询模块的“大脑”，把各部分串起来：
1. 路由：先判断用户这句话要不要查知识库（RAG）；
2. 若走 RAG：多查询检索书籍片段 → 拼进提示词 → 流式生成自然回答（不对外暴露引用痕迹）；
3. 若不走 RAG：基于会话历史直接回答（寒暄、情绪承接等）；
4. 特殊指令：识别到“生成恋爱报告”时，汇总最近对话生成 PDF 报告。

所有分支都带 Redis 会话记忆（RunnableWithMessageHistory）。

和约会助手的对比（帮你建立心智模型）：
- 约会助手用的是 LangGraph（StateGraph + interrupt 人在环）；
- 情感咨询用的是 LangChain Runnable 组合（| 管道、RunnableBranch、RunnableWithMessageHistory），
  没有图节点，而是“条件分支 + 链”。两者都是“把 LLM 调用编排起来”，只是抽象不同。
"""

from __future__ import annotations  # 允许在类型注解里引用尚未定义的类型名

import uuid  # 生成新会话 thread_id
from typing import Any, Iterable  # Any 用于 Runnable 链类型；Iterable 用于流式事件产出

from langchain_classic.chains.combine_documents import create_stuff_documents_chain  # 把多个 Document 塞进同一 prompt 的 RAG 链
from langchain_core.messages import AIMessage, BaseMessage, BaseMessageChunk, HumanMessage  # LangChain 消息类型
from langchain_core.output_parsers import StrOutputParser  # 把 LLM 输出解析为纯字符串
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate  # 聊天提示词模板
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough  # LCEL 组合原语
from langchain_core.runnables.history import RunnableWithMessageHistory  # 自动注入/写回会话历史的 Runnable 包装器

from core.llm import create_llm  # 项目统一的 LLM 工厂
from core.settings import settings  # 全局配置：检索条数、记忆窗口等
from emotion.indexing.service import build_indexes as build_emotion_indexes  # 建索引入口，委托给 indexing 子模块
from emotion.memory import chat_history, trim_input_history  # Redis 会话记忆与历史裁剪
from core.memory.extractor import extract_and_save_emotion_memories, inject_user_memory  # 跨会话长期记忆
from emotion.prompts import DIRECT_SYSTEM_PROMPT, DOCUMENT_PROMPT_TEMPLATE, RAG_ROUTE_PROMPT, RAG_SYSTEM_PROMPT  # 提示词常量
from emotion.reports import create_love_report_from_markdown, stream_report_markdown_from_messages  # 恋爱报告生成
from emotion.retrieval import create_multi_query_retriever, emotion_collection_exists  # 向量检索与集合存在性检查
from emotion.thread_store import emotion_thread_store, make_title_from_message  # 按用户索引会话，支持继续历史对话


def _chunk_text(chunk: Any) -> str:  # 从 LLM 流式分片中安全提取纯文本
    """从流式返回的分片中安全地取出文本内容（兼容消息对象和纯字符串）。"""
    if isinstance(chunk, BaseMessageChunk | BaseMessage):  # LangChain 流式消息分片或完整消息
        return str(chunk.content or "")  # 取 .content 字段并转为字符串
    return str(chunk or "")  # 其他类型（如纯 str）直接转字符串


class EmotionRagService:  # 情感咨询主服务：路由、RAG、直答、报告生成
    """情感咨询服务：封装路由、RAG、直答、报告生成等能力。

    内部对三条链（路由链/RAG 链/直答链）做了懒加载缓存，首次用到才构建。
    """

    def __init__(self) -> None:  # 初始化配置与三条链的懒加载缓存位
        # 读取配置：检索条数、参与推理的历史消息窗口。
        self.similarity_top_k = settings.emotion_similarity_top_k  # 每次向量检索返回的片段数
        self.memory_window_messages = settings.emotion_memory_window_messages  # 送入 LLM 的历史消息条数上限
        # 三条链的缓存位（懒加载）。
        self._rag_chain: RunnableWithMessageHistory | None = None  # 带记忆的 RAG 链缓存
        self._direct_chain: RunnableWithMessageHistory | None = None  # 带记忆的直答链缓存
        self._rag_condition_chain: Any | None = None  # 路由判断链缓存（返回 bool）

    def create_thread(self, user_id: str | None = None) -> str:  # 创建新会话 id，作为 Redis 记忆的 key
        """创建一个新会话 id；若提供 user_id，则登记到该用户的会话列表。"""
        thread_id = str(uuid.uuid4())  # UUID4 保证全局唯一
        if user_id:
            try:
                emotion_thread_store.create_thread(user_id, thread_id)
            except Exception as exc:
                # 索引写入失败不影响开聊，但打印日志便于排查会话列表为空
                print(f"[emotion] create_thread index failed: {exc}")
        return thread_id

    def list_threads(self, user_id: str, *, limit: int = 50) -> list[dict[str, Any]]:
        """列出某用户最近的情感咨询会话摘要。"""
        threads = emotion_thread_store.list_threads(user_id, limit=limit)
        return [
            {
                "threadId": item.thread_id,
                "title": item.title,
                "createdAt": item.created_at,
                "updatedAt": item.updated_at,
            }
            for item in threads
        ]

    def get_messages(self, thread_id: str, *, user_id: str | None = None) -> list[dict[str, str]]:
        """读取某会话的历史消息；若提供 user_id 则校验归属。"""
        cleaned_thread = (thread_id or "").strip()
        if not cleaned_thread:
            raise ValueError("thread_id 不能为空")

        owner = emotion_thread_store.get_owner(cleaned_thread)
        if user_id and owner and owner != user_id:
            raise PermissionError("无权访问该会话")

        history = chat_history(cleaned_thread)
        rows: list[dict[str, str]] = []
        for message in history.messages:
            if isinstance(message, HumanMessage):
                role = "user"
            elif isinstance(message, AIMessage):
                role = "assistant"
            else:
                continue
            content = str(message.content or "").strip()
            if content:
                rows.append({"role": role, "content": content})
        return rows

    def build_indexes(self, book_name: str | None = None) -> dict[str, Any]:  # 委托 indexing 子模块构建向量索引
        """构建/重建书籍向量索引，委托给 indexing 子模块。"""
        return build_emotion_indexes(book_name)  # 转发到 emotion.indexing.service.build_indexes

    def predict_rag_route(self, message: str) -> dict[str, Any]:
        """预测本轮情感咨询是否走 RAG，供统一编排层展示路由意图。"""
        clean = message.strip()
        if self._is_report_requested(clean):
            return {
                "useRag": False,
                "label": "恋爱报告生成",
                "reason": "用户请求生成报告，不走知识库问答",
            }
        if not emotion_collection_exists():
            return {
                "useRag": False,
                "label": "直接对话（知识库未就绪）",
                "reason": "向量索引尚未构建，暂无法检索",
            }
        use_rag = bool(self._rag_condition().invoke({"input": clean}))
        if use_rag:
            return {
                "useRag": True,
                "label": "已启用知识库检索",
                "reason": "问题需要查询恋爱/关系知识库",
            }
        return {
            "useRag": False,
            "label": "直接对话（无需检索）",
            "reason": "寒暄或承接类输入，不查知识库",
        }

    def stream_chat(
        self,
        thread_id: str,
        message: str,
        *,
        user_id: str | None = None,
    ) -> Iterable[dict[str, Any]]:  # 处理一次对话并流式产出事件字典
        """处理一次对话，以“事件字典”的形式流式产出结果。

        产出的事件类型：ready（开始）、delta（增量文本）、report（报告信息）、
        done（结束）、error（出错）。上层路由会把它们包成 SSE 发给前端。
        """
        clean_message = message.strip()  # 去掉首尾空白
        if not clean_message:  # 空消息直接报错
            yield {"type": "error", "message": "消息不能为空!"}  # 产出错误事件
            return  # 提前结束生成器

        if user_id:
            try:
                emotion_thread_store.touch_thread(
                    user_id,
                    thread_id,
                    title=make_title_from_message(clean_message),
                )
            except Exception:
                pass

        yield {"type": "ready"}  # 通知前端：流式响应已开始
        try:
            rag_info = self.predict_rag_route(clean_message)
            yield {
                "type": "rag_route",
                "useRag": rag_info["useRag"],
                "label": rag_info["label"],
                "reason": rag_info.get("reason", ""),
            }

            # 分支一：用户想生成恋爱报告 —— 汇总最近对话，流式生成 Markdown 并转成 PDF。
            if self._is_report_requested(clean_message):  # 关键词命中“生成/下载报告”等
                history = chat_history(thread_id)  # 获取该会话的 Redis 消息历史对象
                messages = trim_input_history({"history": history.messages})["history"]  # 裁剪到最近 N 条
                markdown_parts: list[str] = []  # 累积流式生成的 Markdown 片段
                for text in stream_report_markdown_from_messages(messages):  # LLM 流式写报告
                    markdown_parts.append(text)  # 拼入完整 Markdown
                    yield {"type": "delta", "text": text}  # 每个 token 分片推给前端

                report = create_love_report_from_markdown("".join(markdown_parts))  # Markdown → PDF 落盘
                assistant_text = f"恋爱报告已生成：[{report.filename}]({report.download_url})"  # 助手回复中的 Markdown 链接
                # 把这轮问答写回记忆。
                history.add_messages([HumanMessage(content=clean_message), AIMessage(content=assistant_text)])  # 持久化到 Redis
                if user_id:
                    extract_and_save_emotion_memories(user_id, history.messages)
                yield {"type": "delta", "text": f"\n\n恋爱报告 PDF 已生成，可以点击下方链接下载：{report.filename}"}  # 补充下载提示
                yield {
                    "type": "report",  # 报告元数据事件，供前端展示下载按钮
                    "reportId": report.report_id,  # 报告唯一 id
                    "downloadUrl": report.download_url,  # 下载 API 路径
                    "filename": report.filename,  # PDF 文件名
                }
                yield {"type": "done"}  # 报告分支结束
                return  # 不再走普通问答链

            # 分支二：普通问答。
            # 关键修复：必须先判断向量集合是否已建好，再决定要不要构建 RAG 链。
            # 因为 Chroma(create_collection_if_not_exists=False) 在“构造检索器”那一刻
            # 就会去查集合，集合不存在会直接抛出 “Collection [emotion_books] does not exist”。
            # 所以集合未建好时，直接走直答链，根本不去构造 RAG 链，从而彻底避开该报错。
            if emotion_collection_exists():  # 向量库已就绪，可以走 RAG 路由
                # 集合已就绪：用 RunnableBranch 按 LLM 路由结果在 RAG 链/直答链间二选一。
                # RunnableBranch 语法：((条件 Runnable, 真时走的链), ..., 默认链)
                # 条件链返回 True → 走 RAG；否则走最后一个默认直答链。
                chain: Any = RunnableBranch(
                    (self._rag_condition(), self._rag_chain_with_history()),  # 条件为 True 时走 RAG 链
                    self._direct_chain_with_history(),  # 默认分支：直答链
                )
            else:
                # 集合未建好：一律走直答链，保证对话仍能正常进行（只是没有书籍引用）。
                chain = self._direct_chain_with_history()  # 跳过 RAG，避免查询不存在的集合

            # session_id 会传给 RunnableWithMessageHistory，用来定位 Redis 里哪段会话。
            stream = chain.stream(
                {"input": clean_message},  # 链的标准输入：用户本轮消息
                config={
                    "configurable": {
                        "session_id": thread_id,
                        "user_id": user_id or "",
                    }
                },  # session_id 供 chat_history 工厂定位 Redis key；user_id 供长期记忆
            )

            for chunk in stream:  # 遍历 LLM 流式输出的每个分片
                text = _chunk_text(chunk)  # 从分片中提取纯文本
                if text:  # 跳过空分片
                    yield {"type": "delta", "text": text}  # 增量文本事件推给前端

            if user_id:
                history = chat_history(thread_id)
                extract_and_save_emotion_memories(user_id, history.messages)

            yield {"type": "done"}  # 普通问答流结束
        except Exception as exc:  # 链执行、检索、记忆等任意环节异常
            yield {"type": "error", "message": str(exc)}  # 把异常信息转成错误事件

    def _is_report_requested(self, message: str) -> bool:  # 关键词判断用户是否要生成恋爱报告
        """通过关键词判断用户是否在要求生成/下载恋爱报告。"""
        keywords = ("生成报告", "下载报告", "导出报告", "恋爱报告", "关系报告", "情感报告", "恋爱分析文档")  # 触发报告分支的关键词
        return any(keyword in message for keyword in keywords)  # 任一关键词命中即返回 True

    def _rag_condition(self) -> Any:  # 构建“是否走 RAG”的判断链（懒加载）
        """构建“是否走 RAG”的判断链（懒加载缓存）。

        这里只负责让路由 LLM 判断“这句话是否需要查知识库”（返回是否以 yes 开头）；
        “向量集合是否存在”的前置判断已在 stream_chat 顶层完成，此处不再重复检查。
        """
        if self._rag_condition_chain is not None:  # 已构建过则直接复用
            return self._rag_condition_chain
        llm = create_llm()  # 路由用小模型即可，默认非流式
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", RAG_ROUTE_PROMPT),  # 路由 system 提示：只输出 yes/no
                ("human", "{input}"),  # 用户本轮输入
            ]
        )
        # LCEL 管道：Prompt → LLM → 纯文本 → 布尔值。
        # `|` 是 LangChain 的 Runnable 组合运算符，左边输出作为右边输入。
        self._rag_condition_chain = prompt | llm | StrOutputParser() | RunnableLambda(
            lambda text: str(text).strip().lower().startswith("yes")  # yes 开头 → True，走 RAG 分支
        )
        return self._rag_condition_chain  # 返回可复用的条件 Runnable

    def _rag_chain_with_history(self) -> RunnableWithMessageHistory:  # 构建带会话记忆的 RAG 链（懒加载）
        """构建带会话记忆的 RAG 链（懒加载缓存）。

        流程：检索片段填充 context → 套用 RAG 系统提示 + 历史 + 问题 → 流式生成自然回答。
        """
        if self._rag_chain is not None:  # 已构建过则直接复用
            return self._rag_chain
        llm = create_llm(streaming=True)  # RAG 回答需要流式输出
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", RAG_SYSTEM_PROMPT),  # RAG system 提示，含 {context} 占位符
                MessagesPlaceholder("history"),  # 会话历史占位符，由 RunnableWithMessageHistory 注入
                ("human", "{input}"),  # 用户本轮问题
            ]
        )
        # stuff：把多个 Document“塞进”同一个 prompt 的 {context}（适合片段不太多时）。
        # document_prompt 控制每个片段长什么样（书名/文件/页码）。
        document_prompt = PromptTemplate.from_template(DOCUMENT_PROMPT_TEMPLATE)  # 单片段格式化模板
        stuff_chain = create_stuff_documents_chain(
            llm,  # 生成最终回答的 LLM
            prompt,  # 含 history、input、context 的主提示词
            document_prompt=document_prompt,  # 每个 Document 如何渲染进 context
            document_separator="\n\n",  # 片段之间的分隔符
            document_variable_name="context"  # prompt 中接收检索结果的变量名
        )
        retriever = create_multi_query_retriever(self.similarity_top_k)  # 多查询向量检索器
        # RunnablePassthrough.assign：在原输入上新增 context 字段。
        # 右侧 `(lambda → input) | retriever`：用用户问题检索，得到 Document 列表。
        rag_chain = RunnablePassthrough.assign(context=(lambda values: values["input"]) | retriever) | stuff_chain  # 检索 + 生成
        # RunnableWithMessageHistory：调用前注入 history，调用后把本轮问答写回 Redis。
        # chat_history 是工厂函数：session_id → RedisChatMessageHistory。
        self._rag_chain = RunnableWithMessageHistory(
            RunnableLambda(inject_user_memory) | RunnableLambda(trim_input_history) | rag_chain,  # 注入长期记忆 → 裁剪历史 → RAG
            chat_history,  # 按 session_id 获取 Redis 历史的工厂函数
            input_messages_key="input",  # 用户输入对应的键名
            history_messages_key="history",  # 历史消息对应的键名
        )
        return self._rag_chain  # 返回带记忆的 RAG 链

    def _direct_chain_with_history(self) -> RunnableWithMessageHistory:  # 构建带会话记忆的直答链（懒加载）
        """构建带会话记忆的“直答链”（不检索知识库，懒加载缓存）。"""
        if self._direct_chain is not None:  # 已构建过则直接复用
            return self._direct_chain
        llm = create_llm(streaming=True)  # 直答也需要流式输出
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", DIRECT_SYSTEM_PROMPT),  # 直答 system 提示：不查库
                MessagesPlaceholder("history"),  # 会话历史占位符
                ("human", "{input}"),  # 用户本轮输入
            ]
        )
        self._direct_chain = RunnableWithMessageHistory(
            RunnableLambda(inject_user_memory) | RunnableLambda(trim_input_history) | prompt | llm,  # 注入长期记忆 → 裁剪 → 生成
            chat_history,  # Redis 历史工厂
            input_messages_key="input",  # 用户输入键
            history_messages_key="history",  # 历史消息键
        )
        return self._direct_chain  # 返回带记忆的直答链


# 全局单例：路由层通过它调用情感咨询能力。
emotion_service = EmotionRagService()  # 模块级单例，api/emotion_routes 直接 import 使用
