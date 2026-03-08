"""
ReAct Agent - 智扫通核心对话 Agent
支持流式输出、工具调用、双模式（Q&A / 报告生成）
"""
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from agent.tools.agent_tools import (
    rag_summarize,
    get_weather,
    get_user_location,
    get_user_id,
    get_current_month,
    fetch_external_data,
)
from agent.tools.middleware import (
    log_before_model,
    report_prompt_switch,
    trim_message_history,
)
from model.factory import chat_model
from utils.prompt_loader import load_system_prompts, load_report_prompts
from utils.logger_handler import logger


# 全部可用工具列表
ALL_TOOLS = [
    rag_summarize,
    get_weather,
    get_user_location,
    get_user_id,
    get_current_month,
    fetch_external_data,
]


class ReactAgent:
    """
    智扫通 ReAct Agent
    - 自动判断是 Q&A 模式还是报告生成模式
    - 支持 Streamlit 流式输出
    - 完整工具调用链
    """

    def __init__(self):
        self.llm = chat_model()
        self.tools = ALL_TOOLS
        self._main_prompt_text = load_system_prompts()
        self._report_prompt_text = load_report_prompts()
        self._current_mode = "main"
        self._agent_executor = self._build_agent(self._main_prompt_text)
        logger.info("[ReactAgent] 初始化完成")

    def _build_agent(self, system_prompt: str) -> AgentExecutor:
        """根据 system_prompt 构建 AgentExecutor"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ])
        agent = create_tool_calling_agent(self.llm, self.tools, prompt)
        executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=10,
            return_intermediate_steps=False,
        )
        return executor

    def _switch_mode_if_needed(self, user_message: str):
        """根据用户消息动态切换 Agent 模式"""
        mode, is_report = report_prompt_switch(user_message)
        if mode != self._current_mode:
            self._current_mode = mode
            system_prompt = (
                self._report_prompt_text if is_report
                else self._main_prompt_text
            )
            self._agent_executor = self._build_agent(system_prompt)
            logger.info(f"[ReactAgent] 已切换模式: {mode}")

    def execute_stream(self, user_message: str, chat_history: list = None):
        """
        流式执行 Agent，逐步 yield 输出内容
        
        Args:
            user_message: 用户当前输入
            chat_history: 历史消息列表 [{"role": "user/assistant", "content": "..."}]
        
        Yields:
            str: 生成的文本片段
        """
        if chat_history is None:
            chat_history = []

        # 切换模式
        self._switch_mode_if_needed(user_message)

        # 转换历史消息格式
        lc_history = []
        for msg in chat_history:
            if msg["role"] == "user":
                lc_history.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                lc_history.append(AIMessage(content=msg["content"]))

        # 历史裁剪
        lc_history = trim_message_history(lc_history, max_messages=18)

        # 调用前日志
        log_before_model(lc_history, {"mode": self._current_mode, "user_input": user_message})

        logger.info(f"[ReactAgent] 开始流式执行 | 模式={self._current_mode} | 输入={user_message[:80]}")

        try:
            # 使用 stream 方法支持流式输出
            for chunk in self._agent_executor.stream({
                "input": user_message,
                "chat_history": lc_history,
            }):
                # 提取文本内容
                if "output" in chunk:
                    yield chunk["output"]
                elif isinstance(chunk, dict) and "messages" in chunk:
                    for msg in chunk["messages"]:
                        if hasattr(msg, "content") and msg.content:
                            yield msg.content

        except Exception as e:
            error_msg = f"抱歉，处理您的请求时遇到了问题：{str(e)}"
            logger.error(f"[ReactAgent] 执行失败: {str(e)}")
            yield error_msg

    def execute(self, user_message: str, chat_history: list = None) -> str:
        """
        同步执行 Agent，返回完整回答字符串
        """
        result = ""
        for chunk in self.execute_stream(user_message, chat_history):
            result += chunk
        return result
