<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/LangChain-0.3-green?logo=chainlink&logoColor=white" />
  <img src="https://img.shields.io/badge/ChromaDB-0.5-orange?logo=databricks&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-1.40+-red?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-yellow" />
</p>

<h1 align="center">🤖 智扫通 Agent — 基于 RAG + ReAct 的智能客服系统</h1>

<p align="center">
  <b>LLM × RAG × Agent × Tool Calling — 面向消费者的扫地机器人全周期智能服务助手</b>
</p>

---

## ✨ 项目亮点

| 特性 | 说明 |
|------|------|
| 🧠 **ReAct Agent** | 基于 LangChain `AgentExecutor` 实现 Reasoning + Acting 循环，自主决策工具调用链路 |
| 📚 **RAG 知识检索** | ChromaDB 向量库 + Embedding 语义检索 + LLM 总结生成，支持 `.txt` / `.pdf` / `.md` 多格式知识入库 |
| 🔧 **6 大自定义工具** | RAG 检索、天气查询、用户信息、时间获取、外部数据接入等，Agent 自主规划调用 |
| 🔀 **双模式动态切换** | 中间件自动识别用户意图（智能问答 / 使用报告），运行时切换 System Prompt 与 Agent 行为 |
| 🏭 **多模型工厂模式** | 统一适配 OpenAI / 通义千问 / 智谱 GLM 等主流大模型，一键切换 |
| 🔄 **流式输出** | 支持 Streaming 实时输出，提升用户体验 |
| 📊 **个性化报告** | 根据用户使用数据自动生成月度报告与保养优化建议 |
| 🛡️ **工程化设计** | MD5 文件去重、消息历史裁剪、`@monitor_tool` 耗时与 Trace 观测、结构化错误降级（含 `retryable` / `error_code`）、YAML 配置分离 |
| 🔒 **并发安全与可观测** | 基于 `contextvars.ContextVar` 的异步/多线程用户上下文隔离、`AgentExecutor` 步数与超时熔断、Streamlit 侧边栏实时工具 Trace 监控面板 |
| 🧪 **离线测试覆盖** | `pyproject.toml` 标准化打包；16 项 `pytest` 单元测试覆盖 10 并发线程/协程隔离、否定路由防护、流式过滤与安全诊断 |

---

## 🏗️ 系统架构

```
                         ┌─────────────────────────────────┐
                         │        Streamlit Frontend       │
                         │   (聊天界面 / 侧边栏 / 流式输出)  │
                         └──────────┬──────────────────────┘
                                    │
                         ┌──────────▼──────────────────────┐
                         │       Middleware Layer           │
                         │  意图识别 · 模式切换 · 历史裁剪    │
                         │  工具监控 · 日志记录               │
                         └──────────┬──────────────────────┘
                                    │
                         ┌──────────▼──────────────────────┐
                         │    ReAct Agent (AgentExecutor)   │
                         │  Reasoning + Acting 循环决策      │
                         └──────────┬──────────────────────┘
                                    │
              ┌─────────────────────┼─────────────────────┐
              │                     │                     │
   ┌──────────▼─────────┐ ┌────────▼────────┐ ┌──────────▼─────────┐
   │   RAG Pipeline     │ │  Tool Calling   │ │   Model Factory    │
   │ 向量检索 + LLM 总结  │ │ 6 大自定义工具   │ │ OpenAI / Qwen / GLM│
   └──────────┬─────────┘ └─────────────────┘ └────────────────────┘
              │
   ┌──────────▼──────────┐
   │    ChromaDB          │
   │  向量存储 + 语义检索   │
   └─────────────────────┘
```

---

## 📂 项目结构

```
├── zhisaotong/
│   ├── agent/                      # Agent 核心模块
│   │   ├── react_agent.py          # ReAct Agent：双 Executor 缓存、流式过滤、历史管理
│   │   └── tools/
│   │       ├── agent_tools.py      # 工具集：RAG单例检索/天气/位置/结构化遥测诊断
│   │       └── middleware.py       # 中间件：@monitor_tool Trace队列/异常兜底/模式切换
│   ├── rag/                        # RAG 检索增强生成模块
│   │   ├── rag_service.py          # RAG Chain + 线程安全单例 get_rag_service()
│   │   └── vector_store.py         # 向量库管理：加载/分割/去重(MD5)/持久化
│   ├── model/                      # 模型工厂
│   │   └── factory.py              # 统一创建 Chat Model 和 Embedding Model
│   ├── config/                     # YAML 配置中心
│   │   ├── agent.yml               # LLM 提供商、模型、参数配置
│   │   ├── chroma.yml              # 向量库分割策略与检索参数
│   │   ├── prompts.yml             # 提示词文件路径映射
│   │   └── rag.yml                 # 知识库数据源配置
│   ├── prompts/                    # 提示词模板
│   │   ├── main_prompt.txt         # 主对话模式 System Prompt
│   │   ├── report_prompt.txt       # 报告生成模式 System Prompt
│   │   └── rag_summarize.txt       # RAG 检索总结 Prompt
│   ├── data/                       # 知识库与用户遥测数据
│   │   ├── external/               # 用户月度遥测记录 (user_*.json)
│   │   ├── 选购指南.txt             # 知识文档
│   │   ├── 故障排除.txt
│   │   └── 维护保养.txt
│   ├── utils/                      # 工具类库
│   │   ├── config_handler.py       # YAML 配置加载器
│   │   ├── file_handler.py         # 文件处理 + MD5 去重
│   │   ├── prompt_loader.py        # 提示词模板加载器
│   │   ├── logger_handler.py       # 统一日志
│   │   ├── path_tool.py            # 路径工具
│   │   └── chain_debug.py          # LangChain 链路调试
│   ├── app.py                      # Streamlit 应用入口
│   └── .env.example                # 环境变量模板
├── tests/
│   ├── test_agent_tools.py             # 离线单元测试（单例缓存/监控/确定性工具/流式过滤）
│   └── test_concurrency_and_safety.py  # ContextVar 并发隔离/否定路由/降级协议/电机堵转诊断
├── pyproject.toml                      # 标准包配置与 pytest pythonpath 定义
└── requirements.txt                    # 统一 Python 依赖清单
```

---

## 🔑 核心技术实现

### 1. ReAct Agent — 自主推理与行动

基于 LangChain `create_tool_calling_agent` 构建，Agent 在每轮对话中自主完成 **思考 → 工具选择 → 调用执行 → 观察结果 → 生成回答** 的完整推理链路。

```python
# 核心实现：Agent 自主规划工具调用链
agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, max_iterations=10)
```

**工具集合（Agent 自主选择调用）：**

| 工具 | 功能 | 典型调用场景 |
|------|------|-------------|
| `rag_summarize` | 知识库语义检索 + LLM 总结 | 产品咨询、故障排查、维护建议 |
| `get_weather` | 城市天气查询 | 根据天气推荐清扫计划 |
| `get_user_location` | 获取用户所在城市 | 提供本地化建议 |
| `get_user_id` | 获取当前用户 ID | 个性化报告数据查询 |
| `get_current_month` | 获取系统当前月份 | 月度报告生成 |
| `fetch_external_data` | 获取用户设备使用记录 | 使用报告数据分析 |

### 2. RAG Pipeline — 检索增强生成

采用 **语义切片 → 向量化 → ChromaDB 持久化 → 相似度检索 → LLM 摘要生成** 的完整 RAG 管线：

```python
# RAG Chain 构建
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt_template
    | model
    | StrOutputParser()
)
```

- **文本分割**：`RecursiveCharacterTextSplitter`，chunk_size=500，overlap=50
- **向量存储**：ChromaDB 本地持久化，支持增量更新
- **去重机制**：MD5 哈希校验，避免重复入库
- **检索策略**：Top-K (k=4) 语义相似度检索

### 3. 中间件设计 — 意图识别与动态路由

```
用户消息 → 关键词意图识别 → 动态切换 System Prompt → Agent 执行
               ↓                    ↓
          "报告/月报/耗材..."    "其他问题"
               ↓                    ↓
          报告生成模式           智能问答模式
```

- **意图识别**：结合否定语境过滤与关键词匹配（支持过滤“不要/别/不用生成本月报告…”等否定指令），动态切换并复用缓存的 `main` / `report` 双 Prompt `AgentExecutor`
- **流式过滤与防死循环**：`ReactAgent.execute_stream()` 过滤 `actions`、`steps` 与 `ToolMessage` 中间原始状态块，配合 `max_iterations=6` 与 `max_execution_time=30.0` 防重试死循环
- **历史裁剪**：自动控制 Context Window，保留 System 消息 + 最近 N 轮对话
- **工具监控与可观测面板**：`@monitor_tool` 使用 `time.perf_counter()` 记录毫秒级耗时与内存 Trace 队列，异常降级返回带 `"retryable": false` 与 `"error_code"` 的结构化 JSON；Streamlit 侧边栏实时展示总调用、错误率、均/峰值耗时及最近 Trace
- **并发安全隔离**：采用 `contextvars.ContextVar`（`user_context()`）替代共享全局变量，在多线程与 `asyncio` 协程并发下严格隔离 `user_id` 上下文
- **确定性遥测与安全诊断**：`get_rag_service()` 通过线程锁 + `@functools.lru_cache(maxsize=1)` 避免重复初始化；`compute_telemetry_diagnostics` 额外支持电机堵转电流（`>2.8A`）与电池过温（`>52.0°C`）保护告警及限幅建议

### 4. 多模型适配 — 工厂模式

通过统一的 `ModelFactory` 适配不同 LLM 提供商，修改一行配置即可切换：

```yaml
# config/agent.yml
llm:
  provider: "dashscope"      # openai / dashscope / zhipu
  model_name: "qwen-plus"    # gpt-4o-mini / qwen-plus / glm-4
```

| 提供商 | Chat Model | Embedding Model |
|--------|-----------|-----------------|
| OpenAI | GPT-4o-mini / GPT-4 | text-embedding-3-small |
| DashScope | Qwen-Plus / Qwen-Turbo | text-embedding-v2 |
| 智谱 AI | GLM-4 | — (回退 OpenAI) |

---

## 🚀 快速启动

### 1. 克隆项目

```bash
git clone https://github.com/ewhue/rag-react-agent.git
cd rag-react-agent
```

### 2. 安装依赖（支持可编辑包安装）

```bash
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

### 3. 配置 API Key

```bash
cp zhisaotong/.env.example zhisaotong/.env
# 编辑 .env，填入你的 API Key
```

### 4. 启动应用

```bash
cd zhisaotong
streamlit run app.py
```

浏览器访问 `http://localhost:8501` 即可开始对话。

### 5. 运行单元测试（离线可运行，任意工作目录）

```bash
python -m pytest -v
```

单元测试（16 项离线用例）覆盖：
- `@monitor_tool` 毫秒级耗时统计、Trace 队列与带 `retryable=false` / `error_code` 的降级 JSON
- `contextvars.ContextVar` 10 线程并发与 `asyncio.gather` 协程隔离（零串号）
- `report_prompt_switch` 否定指令过滤与防误切
- `compute_telemetry_diagnostics` 电机堵转/电池过温告警与安全限幅建议
- `get_rag_service()` 线程安全单例与 `ReactAgent.execute_stream()` 中间消息过滤

---

## 💬 功能演示

### 智能问答模式
```
用户: 扫地机器人吸力下降怎么办？
Agent: [调用 rag_summarize 工具] → 检索知识库 → 生成专业回答
  ├── 检查尘盒是否需要清理
  ├── 检查过滤网是否堵塞
  ├── 检查主刷是否缠绕异物
  └── 提供详细排查步骤...
```

### 使用报告模式
```
用户: 帮我生成本月的使用报告
Agent: [调用 get_user_id] → [调用 get_current_month] → [调用 fetch_external_data]
  → 获取用户数据 → 生成个性化月度报告
  ├── 清洁覆盖率分析
  ├── 耗材损耗评估
  ├── 使用习惯总结
  └── 个性化保养建议
```

---

## 🛠️ 扩展指南

**添加新工具**：在 `agent/tools/agent_tools.py` 中使用 `@tool` 装饰器定义，并在 `react_agent.py` 的 `ALL_TOOLS` 中注册。

**扩展知识库**：将 `.txt` / `.pdf` / `.md` 文件放入 `data/` 目录，重启应用后点击"加载知识库"按钮，系统自动完成向量化入库（MD5 去重）。

**切换模型**：修改 `config/agent.yml` 中的 `provider` 和 `model_name` 字段即可。

---

## 📋 技术栈

| 层级 | 技术选型 |
|------|---------|
| LLM 框架 | LangChain 0.3 |
| 大语言模型 | OpenAI GPT / 通义千问 / 智谱 GLM |
| Agent 框架 | ReAct + Tool Calling (AgentExecutor) |
| 向量数据库 | ChromaDB |
| 文本嵌入 | OpenAI Embeddings / DashScope Embeddings |
| 前端交互 | Streamlit |
| 配置管理 | YAML + python-dotenv |
| 文档处理 | LangChain Document Loaders + RecursiveCharacterTextSplitter |

---

## 📄 License

MIT License
