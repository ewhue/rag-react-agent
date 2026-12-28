"""
ReAct Agent - 智扫通核心对话 Agent
支持流式输出、工具调用、双模式（Q&A / 报告生成）
"""
from typing import Any

try:
    from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
except ImportError:
    from langchain.agents import AgentExecutor, create_tool_calling_agent

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from agent.tools.agent_tools import (
    rag_summarize,
    get_weather,
    get_user_location,
    get_user_id,
    get_current_month,
    fetch_external_data,
    user_context,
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
    - 自动判断是 Q&A 模式还是报告生成模式，并缓存双 Prompt Executor
    - 支持干净的流式输出（过滤 Tool Calling 中间原始状态块）
    - 完整工具调用链
    """

    def __init__(self):
        self.llm = chat_model()
        self.tools = ALL_TOOLS
        self._main_prompt_text = load_system_prompts()
        self._report_prompt_text = load_report_prompts()
        self._prompt_texts: dict[str, str] = {
            "main": self._main_prompt_text,
            "report": self._report_prompt_text,
        }
        self._current_mode = "main"
        self._executors: dict[str, AgentExecutor] = {
            "main": self._build_agent(self._main_prompt_text),
        }
        self._agent_executor = self._executors["main"]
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
            max_iterations=6,
            max_execution_time=30.0,
            return_intermediate_steps=False,
        )
        return executor

    def _switch_mode_if_needed(self, user_message: str):
        """根据用户消息动态切换 Agent 模式，并复用已缓存的 Executor"""
        mode, _ = report_prompt_switch(user_message)
        if mode not in self._executors:
            self._executors[mode] = self._build_agent(self._prompt_texts[mode])
            logger.info(f"[ReactAgent] 首次构建并缓存 Executor: {mode}")
        if mode != self._current_mode:
            self._current_mode = mode
            logger.info(f"[ReactAgent] 已切换模式: {mode}")
        self._agent_executor = self._executors[mode]

    @staticmethod
    def _is_intermediate_message(msg: Any) -> bool:
        """判断消息是否为应过滤的中间态/工具观测/非最终助手消息"""
        if isinstance(msg, (ToolMessage, HumanMessage, SystemMessage)):
            return True

        msg_type = getattr(msg, "type", "")
        if msg_type in ("tool", "function", "human", "system"):
            return True

        if isinstance(msg, dict):
            role = msg.get("role")
            if role in ("tool", "function", "user", "system"):
                return True
            if role is not None and role not in ("assistant", "ai"):
                return True
            if msg.get("tool_calls") or msg.get("invalid_tool_calls"):
                return True
            additional = msg.get("additional_kwargs") or {}
            if additional.get("tool_calls") or additional.get("function_call"):
                return True
            return False

        if getattr(msg, "tool_calls", None) or getattr(msg, "invalid_tool_calls", None):
            return True
        if getattr(msg, "tool_call_chunks", None):
            return True
        additional = getattr(msg, "additional_kwargs", None) or {}
        if additional.get("tool_calls") or additional.get("function_call"):
            return True
        if msg_type and msg_type not in ("ai", "AIMessageChunk"):
            return True

        return False

    @staticmethod
    def _extract_message_text(msg: Any) -> str:
        """从 LangChain 消息或字典中安全提取纯文本内容"""
        content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and block.get("type") in (None, "text"):
                    text = block.get("text", "")
                    if text:
                        parts.append(str(text))
            return "".join(parts)
        return ""

    @classmethod
    def extract_final_stream_text(cls, chunk: Any) -> str:
        """
        从 AgentExecutor.stream() 输出块中提取面向用户的最终干净文本，
        过滤 Tool Calling actions/steps/ToolMessage 等中间状态块。
        """
        if isinstance(chunk, str):
            return chunk
        if not isinstance(chunk, dict):
            return ""

        # 最终输出字段优先（避免同块内 messages 重复输出）
        if "output" in chunk:
            output = chunk.get("output")
            return output if isinstance(output, str) else ""

        # 明确丢弃 Tool Calling 调度与工具观察结果中间块
        if "actions" in chunk or "steps" in chunk or "intermediate_steps" in chunk:
            return ""

        if "messages" in chunk and isinstance(chunk["messages"], list):
            parts: list[str] = []
            for msg in chunk["messages"]:
                if cls._is_intermediate_message(msg):
                    continue
                text = cls._extract_message_text(msg)
                if text:
                    parts.append(text)
            return "".join(parts)

        return ""

    def execute_stream(
        self,
        user_message: str,
        chat_history: list = None,
        user_id: str | None = None,
    ):
        """
        流式执行 Agent，逐步 yield 最终干净输出内容（可选按请求绑定隔离 user_id 上下文）

        Args:
            user_message: 用户当前输入
            chat_history: 历史消息列表 [{"role": "user/assistant", "content": "..."}]
            user_id: 可选请求级用户 ID（通过 ContextVar 隔离，避免并发串号）

        Yields:
            str: 生成的干净文本片段
        """
        if chat_history is None:
            chat_history = []

        # 切换模式（复用缓存 Executor）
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
            if user_id is not None:
                with user_context(user_id):
                    for chunk in self._agent_executor.stream({
                        "input": user_message,
                        "chat_history": lc_history,
                    }):
                        text = self.extract_final_stream_text(chunk)
                        if text:
                            yield text
            else:
                for chunk in self._agent_executor.stream({
                    "input": user_message,
                    "chat_history": lc_history,
                }):
                    text = self.extract_final_stream_text(chunk)
                    if text:
                        yield text

        except Exception as e:
            error_msg = f"抱歉，处理您的请求时遇到了问题：{str(e)}"
            logger.error(f"[ReactAgent] 执行失败: {str(e)}")
            yield error_msg

    def execute(
        self,
        user_message: str,
        chat_history: list = None,
        user_id: str | None = None,
    ) -> str:
        """
        同步执行 Agent，返回完整回答字符串
        """
        result = ""
        for chunk in self.execute_stream(user_message, chat_history, user_id=user_id):
            result += chunk
        return result
