"""
中间件 - Agent 调用监控、日志记录、提示词动态切换
"""
import functools
import json
import re
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any
from utils.logger_handler import logger


# ─────────────────────────────────────────────
# 1. 工具调用监控装饰器与内存 Trace 队列
# ─────────────────────────────────────────────
_TRACE_MAXLEN = 500
_trace_lock = threading.Lock()
_tool_traces: deque[dict[str, Any]] = deque(maxlen=_TRACE_MAXLEN)


def _format_args_preview(args: tuple[Any, ...], kwargs: dict[str, Any], max_len: int = 160) -> str:
    """安全格式化工具入参预览，避免超长或异常对象阻塞日志"""
    try:
        preview = f"args={args!r}, kwargs={kwargs!r}"
    except Exception:
        preview = "<unrepresentable args>"
    if len(preview) > max_len:
        return preview[: max_len - 3] + "..."
    return preview


def get_tool_traces(limit: int | None = None) -> list[dict[str, Any]]:
    """
    获取内存中的工具调用 trace 记录快照（按时间升序）。
    Args:
        limit: 可选返回最近 N 条；None 表示返回队列中全部记录。
    """
    with _trace_lock:
        records = list(_tool_traces)
    if limit is None:
        return records
    if limit <= 0:
        return []
    return records[-limit:]


def clear_tool_traces() -> None:
    """清空内存工具调用 trace 队列"""
    with _trace_lock:
        _tool_traces.clear()


def get_tool_metrics_summary() -> dict[str, Any]:
    """统计内存 trace 队列中的工具调用聚合指标"""
    records = get_tool_traces()
    total = len(records)
    if total == 0:
        return {
            "total_calls": 0,
            "success_count": 0,
            "error_count": 0,
            "avg_duration_ms": 0.0,
            "max_duration_ms": 0.0,
            "by_tool": {},
        }

    success_count = sum(1 for r in records if r["status"] == "success")
    error_count = total - success_count
    durations = [float(r["duration_ms"]) for r in records]
    by_tool: dict[str, dict[str, Any]] = {}
    for rec in records:
        name = rec["tool"]
        bucket = by_tool.setdefault(
            name,
            {"calls": 0, "success": 0, "errors": 0, "total_duration_ms": 0.0},
        )
        bucket["calls"] += 1
        if rec["status"] == "success":
            bucket["success"] += 1
        else:
            bucket["errors"] += 1
        bucket["total_duration_ms"] = round(
            bucket["total_duration_ms"] + float(rec["duration_ms"]), 3
        )

    for bucket in by_tool.values():
        bucket["avg_duration_ms"] = round(bucket["total_duration_ms"] / bucket["calls"], 3)

    return {
        "total_calls": total,
        "success_count": success_count,
        "error_count": error_count,
        "avg_duration_ms": round(sum(durations) / total, 3),
        "max_duration_ms": round(max(durations), 3),
        "by_tool": by_tool,
    }


def monitor_tool(func=None, *, raise_on_error: bool = False):
    """
    监控工具调用装饰器：
    - 使用 time.perf_counter() 统计高精度毫秒耗时
    - 记录调用时间、状态、耗时到线程安全内存 trace 队列
    - 捕获异常并返回结构化友好错误提示（防止 Agent 崩溃），可选 raise_on_error=True 透传
    """
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            tool_name = fn.__name__
            start_perf = time.perf_counter()
            timestamp = datetime.now(timezone.utc).isoformat()
            args_preview = _format_args_preview(args, kwargs)
            logger.info(f"[Monitor] ⚡ 工具调用开始: {tool_name} | 参数: {args_preview}")

            try:
                result = fn(*args, **kwargs)
                elapsed_ms = round((time.perf_counter() - start_perf) * 1000, 3)
                with _trace_lock:
                    _tool_traces.append({
                        "tool": tool_name,
                        "status": "success",
                        "duration_ms": elapsed_ms,
                        "timestamp": timestamp,
                        "args_preview": args_preview,
                        "error_type": None,
                        "error": None,
                    })
                logger.info(f"[Monitor] ✅ 工具调用成功: {tool_name} | 耗时: {elapsed_ms}ms")
                return result
            except Exception as exc:
                elapsed_ms = round((time.perf_counter() - start_perf) * 1000, 3)
                with _trace_lock:
                    _tool_traces.append({
                        "tool": tool_name,
                        "status": "error",
                        "duration_ms": elapsed_ms,
                        "timestamp": timestamp,
                        "args_preview": args_preview,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    })
                logger.error(
                    f"[Monitor] ❌ 工具调用失败: {tool_name} | 耗时: {elapsed_ms}ms | "
                    f"类型: {type(exc).__name__} | 错误: {exc}"
                )
                if raise_on_error:
                    raise
                return json.dumps(
                    {
                        "status": "error",
                        "tool": tool_name,
                        "error_type": type(exc).__name__,
                        "error_code": f"TOOL_{type(exc).__name__.upper()}",
                        "retryable": False,
                        "message": f"工具 {tool_name} 执行失败，已安全降级处理：{exc}",
                        "duration_ms": elapsed_ms,
                    },
                    ensure_ascii=False,
                )

        return wrapper

    if func is not None:
        return decorator(func)
    return decorator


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


# 否定前缀匹配（防止“别生成本月报告，快查 E003 报错”误触发报告模式）
_NEGATION_RE = re.compile(
    r"(不要|别|不用|无需|不必|取消|不是|暂不|停止)\s*(生成|查看|导出|做|看)?\s*[^\s，,。；;]{0,8}$"
)


def report_prompt_switch(user_message: str) -> tuple[str, bool]:
    """
    根据用户消息内容，结合否定语境校验判断是否切换到报告生成模式。

    Returns:
        (prompt_mode, is_report_mode)
        prompt_mode: "report" 或 "main"
        is_report_mode: True 表示报告模式
    """
    msg_lower = (user_message or "").lower()
    clauses = [c.strip() for c in re.split(r"[，,。；;！!?？\n]+", msg_lower) if c.strip()]

    is_report = False
    for clause in clauses:
        matched_positions = [clause.find(kw) for kw in REPORT_KEYWORDS if kw in clause]
        if not matched_positions:
            continue
        first_pos = min(matched_positions)
        prefix = clause[:first_pos]
        if _NEGATION_RE.search(prefix) or any(
            neg in prefix[-10:] for neg in ("不要", "别", "不用", "无需", "不必", "取消", "暂不", "停止")
        ):
            logger.info(f"[Middleware] 检测到报告否定指令，保持主模式: {clause[:50]}")
            continue
        is_report = True
        break

    if is_report:
        logger.info(f"[Middleware] 🔀 切换到报告模式 | 触发词匹配: {user_message[:50]}")
        return "report", True
    logger.debug("[Middleware] 使用主对话模式")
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
