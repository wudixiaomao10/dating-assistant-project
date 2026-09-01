"""orchestrator 包：统一多 Agent 编排层。

将约会规划 Agent 与情感咨询 RAG 通过意图路由自动协作，
对外提供单一对话入口，无需用户手动选择模式。
"""

from orchestrator.service import chat_orchestrator

__all__ = ["chat_orchestrator"]
