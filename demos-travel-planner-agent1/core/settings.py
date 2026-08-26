"""全局配置模块。

本模块负责在项目启动时：
1. 读取项目根目录下的 `.env` 文件，把里面的键值对写入环境变量；
2. 把这些环境变量收敛到一个只读的 `Settings` 数据类里，供全项目统一引用。

教学要点：
- 使用 `dataclass(frozen=True)` 让配置对象“不可变”，避免运行时被误改。
- 所有敏感信息（API Key 等）都从环境变量读取，不写死在代码里。
- 提供合理默认值，方便在缺省情况下也能跑通大部分流程。
"""

from __future__ import annotations  # 启用延迟注解求值

import os  # 读取环境变量 os.getenv
from dataclasses import dataclass  # 声明 Settings 数据类
from pathlib import Path  # 跨平台路径处理

from dotenv import load_dotenv  # 从 .env 文件加载变量到 os.environ


# 项目根目录：当前文件是 core/settings.py，parents[1] 即上一级（项目根）。
PROJECT_ROOT = Path(__file__).resolve().parents[1]  # demos-travel-planner-agent 目录绝对路径
# 加载根目录下的 .env 文件，使 os.getenv 能读到里面配置的变量。
load_dotenv(PROJECT_ROOT / ".env")  # 导入本模块时即执行，全局生效


@dataclass(frozen=True)  # frozen=True：实例创建后字段不可修改，当作只读配置快照
class Settings:  # 全项目统一的配置数据类，字段对应各环境变量
    """集中管理所有可配置项的只读配置对象。

    每个字段都对应一个环境变量，并给出默认值；`frozen=True` 表示实例一旦创建就不能再修改。
    """

    # ===== 大模型（Qwen / DashScope，兼容 OpenAI 协议）=====
    dashscope_api_key: str | None = os.getenv("DASHSCOPE_API_KEY")  # LLM 访问密钥
    qwen_model: str = os.getenv("QWEN_MODEL", "qwen-plus")  # 使用的模型名
    qwen_base_url: str = os.getenv(  # OpenAI 兼容接口地址，默认指向 DashScope
        "QWEN_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    )  # getenv 第二参数为未配置时的默认值

    # ===== 外部工具 API =====
    tavily_api_key: str | None = os.getenv("TAVILY_API_KEY")  # 联网搜索
    amap_api_key: str | None = os.getenv("AMAP_API_KEY")  # 高德地图（地理编码/天气/公交）
    map_timeout_seconds: float = float(os.getenv("MAP_TIMEOUT_SECONDS", "5"))  # 地图请求超时（秒）

    # ===== 情感咨询 RAG 插件 =====
    emotion_rag_plugin: str = os.getenv("EMOTION_RAG_PLUGIN", "modular_rag")  # 激活的 RAG 插件 id
    modular_rag_root: Path = (  # modular_rag 插件根目录（默认使用项目内 bundled 副本）
        Path(os.getenv("MODULAR_RAG_ROOT")).resolve()
        if os.getenv("MODULAR_RAG_ROOT")
        else (PROJECT_ROOT / "modular_rag").resolve()
    )
    modular_rag_config: str = os.getenv("MODULAR_RAG_CONFIG", "")  # 可选：自定义 settings.yaml 路径
    modular_rag_collection: str = os.getenv(
        "MODULAR_RAG_COLLECTION",
        os.getenv("EMOTION_COLLECTION_NAME", "knowledge_hub"),
    )  # MODULAR-RAG 向量集合名
    emotion_books_dir: Path = Path(
        os.getenv("EMOTION_BOOKS_DIR", PROJECT_ROOT / "data" / "emotion_books"),
    )  # 恋爱书籍 PDF 根目录
    emotion_similarity_top_k: int = int(os.getenv("EMOTION_SIMILARITY_TOP_K", "4"))  # 检索返回条数

    # 旧版远程 Chroma 配置（已弃用，仅兼容遗留 .env）
    chroma_host: str | None = os.getenv("CHROMA_HOST")  # 远程 Chroma 地址（不再用于检索）
    chroma_port: int = int(os.getenv("CHROMA_PORT", "8000"))  # 远程 Chroma 端口（不再用于检索）
    emotion_collection_name: str = os.getenv("EMOTION_COLLECTION_NAME", "emotion_books")  # 旧集合名（兼容）
    emotion_embed_model: str = os.getenv("EMOTION_EMBED_MODEL", "text-embedding-v3")  # 旧嵌入模型（兼容）
    emotion_embed_dim: int = int(os.getenv("EMOTION_EMBED_DIM", "1024"))  # 旧向量维度（兼容）

    # ===== 认证（JWT + 用户存储）=====
    jwt_secret: str = os.getenv("JWT_SECRET", "dev-change-me-dating-assistant-jwt-secret")  # JWT 签名密钥
    jwt_expire_hours: int = int(os.getenv("JWT_EXPIRE_HOURS", "168"))  # token 有效期（默认 7 天）
    auth_backend: str = os.getenv("AUTH_BACKEND", "redis")  # redis | mysql
    auth_redis_key_prefix: str = os.getenv("AUTH_REDIS_KEY_PREFIX", "auth:user:")  # Redis 用户 key 前缀
    database_url: str | None = os.getenv("DATABASE_URL")  # MySQL 连接串（AUTH_BACKEND=mysql 时必填）

    # ===== 统一记忆基础设施（Redis）=====
    redis_url: str | None = os.getenv("REDIS_URL")  # Redis 连接串
    memory_enabled: bool = os.getenv("MEMORY_ENABLED", "true").lower() in {"1", "true", "yes", "on"}  # 是否启用记忆
    chat_redis_key_prefix: str = os.getenv("CHAT_REDIS_KEY_PREFIX", "chat:")  # 通用会话 key 前缀
    chat_memory_ttl_seconds: int = int(
        os.getenv("CHAT_MEMORY_TTL_SECONDS", os.getenv("EMOTION_MEMORY_TTL_SECONDS", "604800"))
    )  # 会话消息 TTL（秒）
    chat_memory_window_messages: int = int(
        os.getenv("CHAT_MEMORY_WINDOW_MESSAGES", os.getenv("EMOTION_MEMORY_WINDOW_MESSAGES", "20"))
    )  # 送入 LLM 的最近消息条数
    emotion_redis_key_prefix: str = os.getenv("EMOTION_REDIS_KEY_PREFIX", "emotion:chat:")  # 情感咨询会话前缀
    date_redis_key_prefix: str = os.getenv("DATE_REDIS_KEY_PREFIX", "date:chat:")  # 约会规划会话前缀（预留）
    user_memory_redis_key_prefix: str = os.getenv("USER_MEMORY_REDIS_KEY_PREFIX", "memory:user:")  # 长期记忆前缀
    user_memory_ttl_seconds: int = int(os.getenv("USER_MEMORY_TTL_SECONDS", "2592000"))  # 长期记忆 TTL（默认 30 天）
    user_memory_max_items: int = int(os.getenv("USER_MEMORY_MAX_ITEMS", "50"))  # 单用户长期记忆条数上限
    date_checkpoint_backend: str = os.getenv("DATE_CHECKPOINT_BACKEND", "memory")  # memory | redis | sqlite
    date_sqlite_checkpoint_path: Path = Path(
        os.getenv("DATE_SQLITE_CHECKPOINT_PATH", PROJECT_ROOT / "data" / "date_checkpoints.sqlite")
    )  # SQLite checkpointer 文件路径

    # 兼容旧环境变量名（与 chat_memory_* 读取同一组配置）
    emotion_memory_ttl_seconds: int = int(
        os.getenv("EMOTION_MEMORY_TTL_SECONDS", os.getenv("CHAT_MEMORY_TTL_SECONDS", "604800"))
    )
    emotion_memory_window_messages: int = int(
        os.getenv("EMOTION_MEMORY_WINDOW_MESSAGES", os.getenv("CHAT_MEMORY_WINDOW_MESSAGES", "20"))
    )

    # 恋爱报告 PDF 输出目录（相对路径会在使用时拼到项目根下）。
    emotion_reports_dir: Path = Path(os.getenv("EMOTION_REPORTS_DIR", PROJECT_ROOT / "data" / "emotion_reports"))  # 报告存储目录


# 全局唯一的配置单例，其他模块通过 `from core.settings import settings` 使用。
settings = Settings()  # 模块加载时实例化，全项目共享同一配置快照
