# 🤖 智扫通 Agent

> 面向消费者（toC）的扫地/扫拖机器人全周期智能客服系统

## 项目功能

### 1. 智能问答服务
- 处理购买前的产品咨询（功能、价格、对比等）
- 解决购买后的使用问题（操作指导、故障处理、维护建议等）
- 基于 RAG 技术，从知识库中检索准确信息并生成自然语言回答

### 2. 使用报告与优化建议生成
- 针对已购买用户，分析扫地机器人使用数据（清洁频率、耗材状态、错误日志等）
- 生成个性化报告，总结使用情况并提供优化建议
- 支持用户主动查询或定期查看

## 技术架构

```
app.py (Streamlit UI)
    └── agent/react_agent.py (ReactAgent)
            ├── agent/tools/agent_tools.py (工具集)
            ├── agent/tools/middleware.py (中间件)
            ├── rag/rag_service.py (RAG服务)
            │       └── rag/vector_store.py (向量库)
            └── model/factory.py (模型工厂)

utils/
    ├── config_handler.py  # 配置加载
    ├── file_handler.py    # 文件处理、MD5去重
    ├── logger_handler.py  # 日志
    ├── path_tool.py       # 路径工具
    └── prompt_loader.py   # 提示词加载
```

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

**方式一：环境变量（推荐）**
```bash
# OpenAI
export OPENAI_API_KEY="your-api-key"

# 或阿里云 DashScope (Qwen)
export DASHSCOPE_API_KEY="your-dashscope-key"
```

**方式二：.env 文件**
```bash
cp .env.example .env
# 编辑 .env 填入你的 API Key
```

### 3. 修改模型配置（可选）
编辑 `config/agent.yml`，选择适合的模型：

```yaml
llm:
  provider: "dashscope"     # 改为 dashscope 使用 Qwen
  model_name: "qwen-plus"   # 或 qwen-turbo / qwen-max
```

### 4. 启动应用
```bash
streamlit run app.py
```

浏览器打开 `http://localhost:8501`

### 5. 初始化知识库
在 Streamlit 界面侧边栏点击 **"🔄 加载/更新知识库"** 按钮

## 使用说明

### 智能问答
直接输入问题，如：
- "扫地机器人吸力下降怎么办？"
- "主刷多久需要更换一次？"
- "如何设置定时清扫？"

### 生成使用报告
输入报告相关关键词，自动切换报告模式：
- "生成我本月的使用报告"
- "查看我的机器使用情况"
- "分析耗材状态"

### 模拟数据
演示账号：用户ID `1001`、`1002`、`1003`（侧边栏可切换）

## 目录结构

```
zhisaotong/
├── agent/
│   ├── tools/
│   │   ├── agent_tools.py    # 全部工具定义
│   │   └── middleware.py     # 监控、日志、模式切换
│   └── react_agent.py        # 核心 Agent
├── config/
│   ├── agent.yml             # LLM 配置
│   ├── chroma.yml            # 向量库配置
│   ├── prompts.yml           # 提示词路径配置
│   └── rag.yml               # RAG 配置
├── data/
│   ├── external/             # 用户使用数据（JSON）
│   ├── 扫地机器人100问.txt   # 知识库文档
│   ├── 故障排除.txt
│   ├── 维护保养.txt
│   └── 选购指南.txt
├── logs/                     # 运行日志
├── model/
│   └── factory.py            # LLM & Embedding 工厂
├── prompts/
│   ├── main_prompt.txt       # 主 Agent 提示词
│   ├── rag_summarize.txt     # RAG 提示词
│   └── report_prompt.txt     # 报告生成提示词
├── rag/
│   ├── rag_service.py        # RAG 服务
│   └── vector_store.py       # 向量库管理
├── utils/
│   ├── config_handler.py
│   ├── file_handler.py
│   ├── logger_handler.py
│   ├── path_tool.py
│   └── prompt_loader.py
├── app.py                    # Streamlit 主应用
├── requirements.txt
└── README.md
```

## 扩展指南

### 添加新工具
在 `agent/tools/agent_tools.py` 中，使用 `@tool` 装饰器定义新工具，
然后在 `agent/react_agent.py` 的 `ALL_TOOLS` 列表中注册即可。

### 添加知识库文档
将 `.txt` 或 `.pdf` 文件放入 `data/` 目录，
重启应用后点击"加载/更新知识库"按钮即可自动入库。

### 切换模型
修改 `config/agent.yml` 中的 `provider` 和 `model_name` 字段，
支持 OpenAI、DashScope (Qwen)、智谱 GLM 等兼容 OpenAI 接口的模型。
