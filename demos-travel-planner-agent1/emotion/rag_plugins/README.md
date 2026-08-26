# 情感咨询 RAG 插件

约会助手通过插件接口接入 RAG 后端，核心代码（`service.py`）只依赖 `EmotionRagPlugin`。

## 当前插件

| 插件 id | 说明 |
|---------|------|
| `modular_rag` | 项目内 bundled 的 MODULAR-RAG（`../modular_rag/`） |

## 配置

`.env`：

```env
EMOTION_RAG_PLUGIN=modular_rag
MODULAR_RAG_COLLECTION=knowledge_hub
EMOTION_BOOKS_DIR=data/emotion_books
```

依赖安装：

```powershell
pip install -r requirements.txt
pip install -r requirements-rag.txt
```

默认 RAG 根目录为 **`demos-travel-planner-agent1/modular_rag/`**，无需外部仓库。

## 新增插件

1. 在 `emotion/rag_plugins/your_plugin/` 实现 `EmotionRagPlugin`
2. `@register_plugin("your_plugin")` 注册
3. 在 `emotion/rag_plugins/__init__.py` import 插件包
4. 设置 `EMOTION_RAG_PLUGIN=your_plugin`
