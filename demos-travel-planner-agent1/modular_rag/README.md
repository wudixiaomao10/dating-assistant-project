# MODULAR-RAG（已合并到约会助手项目）

本目录为 **MODULAR-RAG-MCP-SERVER** 的核心代码副本，与约会助手同仓维护。

## 目录

| 路径 | 说明 |
|------|------|
| `src/` | RAG 引擎（ingestion、hybrid search、vector store） |
| `config/settings.yaml` | RAG 配置（embedding、chroma、rerank） |
| `scripts/` | ingest / query 命令行工具 |
| `data/db/` | Chroma + BM25 索引数据 |

## 建库 / 查询

在项目根 `demos-travel-planner-agent1` 下：

```powershell
python modular_rag/scripts/ingest.py --path data/emotion_books --collection knowledge_hub --force
python modular_rag/scripts/query.py --query "测试" --collection knowledge_hub
```

## 与 emotion 插件的关系

`emotion/rag_plugins/modular_rag/` 通过 `bridge.py` 加载本目录（默认 `PROJECT_ROOT/modular_rag`），无需外部 `E:/agent/MODULAR-RAG-MCP-SERVER`。
