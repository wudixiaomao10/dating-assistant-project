# 约会助手 · Dating Assistant

> 基于 LangGraph + FastAPI + React 的中文约会与情感咨询智能助手。  
> 支持 **约会方案规划**（Human-in-the-Loop 状态机）与 **情感咨询 RAG**（混合检索 + 长期记忆），并提供完整的 Web 对话界面。

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.1+-000000)](https://langchain-ai.github.io/langgraph/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)

---

## 项目简介

约会助手是一个面向中文场景的智能对话应用，将 **Agent 编排**、**检索增强生成（RAG）** 与 **长期记忆** 整合在同一套前后端架构中。用户可以通过 Web 界面完成两类核心任务：

- **约会规划**：像和真人顾问对话一样，逐步补充地点、时间、偏好，最终获得包含天气、交通、活动、餐饮乃至酒店的完整方案；不满意时可追问迭代。
- **情感咨询**：基于恋爱类书籍知识库，结合会话上下文与跨会话记忆，提供情感疏导、恋爱建议，并支持生成恋爱报告。

后端以 FastAPI 对外暴露 REST / SSE 接口；前端为独立的 React 应用，负责对话交互、流式渲染与方案卡片展示。

---

## 功能概览

| 模块 | 说明 |
|------|------|
| **约会规划 Agent** | 收集地点 / 日期 / 偏好，并行查询天气、交通、活动、餐饮与酒店，生成完整约会方案；支持 interrupt / resume 追问与方案迭代 |
| **情感咨询 RAG** | 基于恋爱类书籍的混合检索（Dense + BM25 + Rerank），智能路由决定是否走知识库；可生成恋爱报告 PDF |
| **统一记忆** | Redis 会话历史 + 跨会话长期用户记忆，侧边栏「我的记忆」可查看与管理 |
| **用户认证** | JWT 登录注册，支持 MySQL / Redis 两种用户存储后端 |
| **流式对话** | SSE 实时推送节点进度、中断追问与最终回复，前端 Markdown 渲染 |

---

## 系统架构

```mermaid
flowchart TB
    subgraph Frontend["front/ · React + Vite"]
        UI[Web UI]
    end

    subgraph Backend["demos-travel-planner-agent1/ · FastAPI"]
        API[api/main.py]
        Date[约会规划<br/>LangGraph Agent]
        Emotion[情感咨询<br/>RAG Service]
        Auth[认证 JWT]
        Memory[记忆模块]
    end

    subgraph External["外部服务"]
        Qwen[DashScope / Qwen]
        Tavily[Tavily 搜索]
        AMap[高德地图]
        Redis[(Redis)]
        MySQL[(MySQL)]
        Chroma[(Chroma + BM25)]
    end

    UI -->|REST / SSE| API
    API --> Date
    API --> Emotion
    API --> Auth
    API --> Memory
    Date --> Qwen
    Date --> Tavily
    Date --> AMap
    Emotion --> Qwen
    Emotion --> Chroma
    Auth --> MySQL
    Auth --> Redis
    Memory --> Redis
    Date --> Redis
```

---

## 技术栈

**后端**

- [LangGraph](https://langchain-ai.github.io/langgraph/) — 约会规划状态机编排（HITL interrupt / resume）
- [LangChain](https://python.langchain.com/) — 情感咨询 LCEL 链式编排
- [FastAPI](https://fastapi.tiangolo.com/) + SSE — REST API 与流式响应
- [Qwen / DashScope](https://dashscope.aliyun.com/) — 大语言模型（OpenAI 兼容接口）
- [Tavily](https://tavily.com/) — 联网搜索（活动 / 餐饮 / 酒店）
- [JioNLP](https://github.com/dongrixinyu/JioNLP) — 中文相对日期解析
- [Redis](https://redis.io/) — 会话记忆、Checkpoint、用户存储（可选）
- [MySQL](https://www.mysql.com/) — 用户账号持久化
- 自研 **MODULAR-RAG** — Dense + Sparse 混合检索 + Rerank

**前端**

- [React 19](https://react.dev/) + [TypeScript](https://www.typescriptlang.org/)
- [Vite 8](https://vite.dev/) + [Tailwind CSS 4](https://tailwindcss.com/)
- [react-markdown](https://github.com/remarkjs/react-markdown) — 消息与方案卡片渲染

---

## 项目结构

```text
dating-assistant-project/
├── demos-travel-planner-agent1/   # Python 后端
│   ├── agent/                     # 约会规划 LangGraph 图（nodes / state / graph）
│   ├── api/                       # FastAPI 路由（auth / date / emotion / memory）
│   ├── core/                      # 配置、认证、记忆、LLM 工厂
│   ├── emotion/                   # 情感咨询 RAG 服务与插件
│   ├── modular_rag/               # 混合检索引擎（Chroma + BM25 + Rerank）
│   ├── data/emotion_books/        # 情感咨询知识库 PDF
│   └── langgraph.json             # LangGraph CLI 图配置
│
└── front/                         # React 前端
    ├── src/                       # 页面、API 客户端、认证、记忆面板
    └── public/branding/           # 品牌资源
```

---

## 核心能力说明

### 约会规划 Agent

LangGraph 图定义于 `agent/graph.py`，采用 **Human-in-the-Loop** 设计：

1. **串行追问** — 收集约会地点 / 日期 / 时长 → 确认出发地 → 询问出行方式与偏好
2. **并行检索** — 天气与穿搭、交通方案、餐饮候选同步执行；活动候选结合天气结果筛选
3. **方案整合** — 汇总信息生成完整约会方案，并询问用户是否满意
4. **迭代优化** — 不满意时抽取约束（必须避开 / 倾向偏好等），按需重查并重新生成

相对日期（今天 / 明天 / 本周六等）通过 JioNLP 按 `Asia/Shanghai` 解析；「周末」等模糊表达会主动追问确认。

### 情感咨询 RAG

情感模块位于 `emotion/`，与约会 Agent 采用不同编排范式：

- **LangChain Runnable** 组合（路由链 + RAG 链 + 直答链），而非 LangGraph 图
- **智能路由** — 判断用户输入是否需要检索知识库（寒暄走直答，专业问题走 RAG）
- **混合检索** — 通过 `modular_rag/` 执行 Dense + BM25 融合检索与 Rerank
- **恋爱报告** — 识别特定指令后，汇总近期对话生成 PDF 报告

---

## 许可证

本项目仅供学习与研究使用。如需商用，请自行确认各 API 服务（DashScope、Tavily、高德等）的使用条款。
