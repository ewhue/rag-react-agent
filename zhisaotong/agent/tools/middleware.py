"""
中间件 - Agent 调用监控、日志记录、提示词动态切换
"""
import time
import functools
from typing import Any
from utils.logger_handler import logger


# ─────────────────────────────────────────────
# 1. 工具调用监控装饰器
# ─────────────────────────────────────────────
def monitor_tool(func):
    """
    监控工具调用：记录调用时间、耗时、成功/失败状态
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        tool_name = func.__name__
        start_time = time.time()
        logger.info(f"[Monitor] ⚡ 工具调用开始: {tool_name} | 参数: {args} {kwargs}")
        try:
            result = func(*args, **kwargs)
            elapsed = round((time.time() - start_time) * 1000, 2)
            logger.info(f"[Monitor] ✅ 工具调用成功: {tool_name} | 耗时: {elapsed}ms")
            return result
        except Exception as e:
            elapsed = round((time.time() - start_time) * 1000, 2)
            logger.error(f"[Monitor] ❌ 工具调用失败: {tool_name} | 耗时: {elapsed}ms | 错误: {str(e)}")
            raise
    return wrapper


# ─────────────────────────────────────────────
# 2. LLM 调用前日志记录
# ─────────────────────────────────────────────
def log_before_model(messages: list, context: dict = None) -> list:
    """
    在 LLM 调用前记录消息内容，便于调试和审计
    返回原始消息列表（不修改内容）
    """
    logger.debug(f"[Middleware] LLM 调用前 | 消息数量: {len(messages)}")
    for i, msg in enumerate(messages):
        role = getattr(msg, "type", "unknown")
        content_preview = str(getattr(msg, "content", ""))[:100]
        logger.debug(f"[Middleware] [{i}] role={role} | content={content_preview}...")

    if context:
        logger.debug(f"[Middleware] 上下文信息: {context}")

    return messages


# ─────────────────────────────────────────────
# 3. 报告模式提示词切换
# ─────────────────────────────────────────────
# 报告模式触发关键词
REPORT_KEYWORDS = [
    "报告", "使用报告", "保养报告", "月报", "使用情况",
    "使用记录", "耗材", "清洁频率", "清洁率", "维护建议",
    "本月", "上月", "机器状态", "使用分析"
]


def report_prompt_switch(user_message: str) -> tuple[str, bool]:
    """
    根据用户消息内容，判断是否需要切换到报告生成模式
    
    Returns:
        (prompt_mode, is_report_mode)
        prompt_mode: "report" 或 "main"
        is_report_mode: True 表示报告模式
    """
    msg_lower = user_message.lower()
    is_report = any(kw in msg_lower for kw in REPORT_KEYWORDS)

    if is_report:
        logger.info(f"[Middleware] 🔀 切换到报告模式 | 触发词匹配: {user_message[:50]}")
        return "report", True
    else:
        logger.debug(f"[Middleware] 使用主对话模式")
        return "main", False


# ─────────────────────────────────────────────
# 4. 消息历史长度控制
# ─────────────────────────────────────────────
def trim_message_history(messages: list, max_messages: int = 20) -> list:
    """
    控制历史消息长度，保留最近 N 条（保留 system 消息）
    防止 context window 溢出
    """
    if len(messages) <= max_messages:
        return messages

    system_msgs = [m for m in messages if getattr(m, "type", "") == "system"]
    other_msgs = [m for m in messages if getattr(m, "type", "") != "system"]

    # 保留最近的对话
    trimmed = other_msgs[-(max_messages - len(system_msgs)):]
    result = system_msgs + trimmed
    logger.info(f"[Middleware] 消息历史裁剪: {len(messages)} -> {len(result)}")
    return result
