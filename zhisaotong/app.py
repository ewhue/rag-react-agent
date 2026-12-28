"""
智扫通 Agent - Streamlit 主应用
运行方式: streamlit run app.py
"""
import sys
import os

# 确保项目根目录在 Python 路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 加载 .env 文件中的环境变量（API Key 等）
from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from agent.react_agent import ReactAgent
from agent.tools.middleware import (
    clear_tool_traces,
    get_tool_metrics_summary,
    get_tool_traces,
)
from rag.rag_service import reset_rag_service_cache
from rag.vector_store import VectorStoreService
from utils.logger_handler import logger

# ─────────────────────────────────────────────
# 页面配置
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="智扫通 Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# 自定义样式
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 1rem;
    }
    .chat-stats {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 0.8rem;
        margin-bottom: 0.5rem;
        border-left: 4px solid #667eea;
    }
    .tool-badge {
        background: #e3f2fd;
        color: #1565c0;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.8em;
        margin: 2px;
    }
    .stChatMessage {
        padding: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# 初始化 Session State
# ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent" not in st.session_state:
    st.session_state.agent = None
if "kb_loaded" not in st.session_state:
    st.session_state.kb_loaded = False
if "user_id" not in st.session_state:
    st.session_state.user_id = "1001"


# ─────────────────────────────────────────────
# 侧边栏
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 智扫通 Agent")
    st.markdown("专业扫地机器人全周期服务助手")
    st.divider()

    # 用户 ID 设置
    st.markdown("### 👤 用户设置")
    user_id_input = st.text_input(
        "用户 ID",
        value=st.session_state.user_id,
        help="输入您的用户ID（演示：1001、1002、1003）"
    )
    if user_id_input != st.session_state.user_id:
        st.session_state.user_id = user_id_input
        st.success(f"✅ 当前会话用户已切换为: {user_id_input}")

    st.divider()

    # 知识库管理
    st.markdown("### 📚 知识库管理")
    if st.button("🔄 加载/更新知识库", use_container_width=True):
        with st.spinner("正在加载知识库..."):
            try:
                vs = VectorStoreService()
                vs.load_document()
                reset_rag_service_cache()
                st.session_state.kb_loaded = True
                st.success("✅ 知识库加载完成！")
                logger.info("知识库加载成功")
            except Exception as e:
                st.error(f"❌ 知识库加载失败: {str(e)}")
                logger.error(f"知识库加载失败: {e}")

    kb_status = "✅ 已加载" if st.session_state.kb_loaded else "⚠️ 未加载"
    st.caption(f"知识库状态: {kb_status}")

    st.divider()

    # 快捷问题
    st.markdown("### 💡 快捷示例")
    quick_questions = [
        "扫地机器人吸力下降怎么办？",
        "主刷多久需要更换？",
        "如何设置定时清扫？",
        "生成我本月的使用报告",
        "帮我推荐适合宠物家庭的机型",
        "E003错误码是什么意思？",
    ]

    for q in quick_questions:
        if st.button(q, use_container_width=True, key=f"quick_{q[:10]}"):
            st.session_state.quick_input = q

    st.divider()

    # 清除对话
    if st.button("🗑️ 清除对话记录", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    # Agent 初始化
    if st.button("🚀 初始化 Agent", use_container_width=True):
        with st.spinner("正在初始化 Agent..."):
            try:
                st.session_state.agent = ReactAgent()
                st.success("✅ Agent 初始化完成！")
            except Exception as e:
                st.error(f"❌ 初始化失败: {str(e)}\n\n请检查 API Key 配置。")

    st.divider()

    # 工具调用观测面板（@monitor_tool 实时 Trace 与聚合指标）
    st.markdown("### 📊 工具调用观测面板")
    metrics = get_tool_metrics_summary()
    m_col1, m_col2 = st.columns(2)
    m_col1.metric("总调用", metrics["total_calls"])
    m_col2.metric("失败次数", metrics["error_count"])
    st.caption(
        f"平均耗时: {metrics['avg_duration_ms']} ms · 峰值: {metrics['max_duration_ms']} ms"
    )
    if metrics["by_tool"]:
        with st.expander("按工具统计与最近 Trace", expanded=False):
            for t_name, t_stat in metrics["by_tool"].items():
                st.write(
                    f"- `{t_name}`: {t_stat['calls']} 次 "
                    f"(成功 {t_stat['success']} / 失败 {t_stat['errors']}, "
                    f"均耗时 {t_stat['avg_duration_ms']} ms)"
                )
            recent_traces = get_tool_traces(limit=8)
            if recent_traces:
                st.markdown("**最近调用链:**")
                for tr in reversed(recent_traces):
                    icon = "✅" if tr["status"] == "success" else "❌"
                    st.caption(f"{icon} `{tr['tool']}` · {tr['duration_ms']} ms")
    if st.button("🧹 清空观测 Trace", use_container_width=True):
        clear_tool_traces()
        st.rerun()

    st.divider()
    st.markdown("""
    <small>
    **配置提示**：  
    请设置环境变量 `OPENAI_API_KEY`  
    或修改 `config/agent.yml` 选择其他模型
    </small>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# 主界面
# ─────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🤖 智扫通 Agent</h1>
    <p>专业扫地/扫拖机器人全周期智能服务助手</p>
</div>
""", unsafe_allow_html=True)

# 功能介绍标签
col1, col2, col3 = st.columns(3)
with col1:
    st.info("💬 **智能问答**\n购前咨询 · 使用指导 · 故障排查")
with col2:
    st.info("🔍 **知识检索**\n维护保养 · 选购指南 · 专业解答")
with col3:
    st.info("📊 **使用报告**\n月度分析 · 耗材状态 · 优化建议")

st.divider()

# ─────────────────────────────────────────────
# 聊天区域
# ─────────────────────────────────────────────
# 显示历史消息
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 欢迎消息
if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown("""
👋 **你好！我是智扫通专属服务助手。**

我可以帮您：
- 🔧 解答扫地机器人的使用、故障、维护问题
- 🛒 提供专业的选购建议
- 📊 生成您的机器使用情况报告和保养建议

**您可以直接输入问题，或点击左侧的快捷示例开始！**

> 💡 提示：输入"生成我本月的使用报告"即可获取个性化月度报告
        """)

# 处理快捷输入
if hasattr(st.session_state, "quick_input"):
    user_input = st.session_state.quick_input
    del st.session_state.quick_input
else:
    user_input = None

# 聊天输入框
chat_input = st.chat_input("请输入您的问题（如：扫地机器人吸力下降怎么办？）")
if chat_input:
    user_input = chat_input

# 处理用户输入
if user_input:
    # 显示用户消息
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    # 初始化 Agent（如果尚未初始化）
    if st.session_state.agent is None:
        with st.spinner("正在初始化 Agent..."):
            try:
                st.session_state.agent = ReactAgent()
            except Exception as e:
                error_msg = f"❌ Agent 初始化失败，请检查 API Key 配置。\n\n错误详情：{str(e)}"
                with st.chat_message("assistant"):
                    st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
                st.stop()

    # 生成回答（流式）
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""

        try:
            # 构建历史消息（不含最新这条）
            history = st.session_state.messages[:-1]

            with st.spinner("🤔 思考中..."):
                for chunk in st.session_state.agent.execute_stream(
                    user_input,
                    history,
                    user_id=st.session_state.user_id,
                ):
                    full_response += chunk
                    response_placeholder.markdown(full_response + "▌")

            response_placeholder.markdown(full_response)

        except Exception as e:
            full_response = f"抱歉，处理您的请求时出现了问题：{str(e)}\n\n请检查网络连接和 API Key 配置。"
            response_placeholder.error(full_response)
            logger.error(f"Agent 执行错误: {e}")

    # 保存 AI 回复
    st.session_state.messages.append({"role": "assistant", "content": full_response})
